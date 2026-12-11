"""Vector figure detector, 300-DPI cropper, and transcription loader."""

import json
import re
from pathlib import Path

import pymupdf

from app.ingestion.text_utils import (
    CAPTION_RE,
    dehyphenate_lines,
    normalize_whitespace,
    resolve_section_by_code,
)
from app.schemas import ExtractedFigure

BODY_PROSE_MIN_FONT = 9.4


def _is_body_or_header_block(block: dict) -> bool:
    """Return True if a text block is body prose, a heading, or a caption (not figure labels)."""
    if "lines" not in block or not block["lines"]:
        return False
    first_span = block["lines"][0]["spans"][0]
    font_size = float(first_span["size"])
    text = normalize_whitespace(
        " ".join(
            "".join(span["text"] for span in line["spans"])
            for line in block["lines"]
        )
    )
    if not text:
        return False
    # Running header/footer
    if block["bbox"][1] < 45.0 or block["bbox"][3] > 675.0:
        return True
    # Any Table or Figure caption
    if CAPTION_RE.match(text):
        return True
    # Body prose, section headings, callout box titles ("Worked Example:", etc.)
    if font_size >= BODY_PROSE_MIN_FONT:
        return True
    if text.startswith("Worked Example:") or text.startswith("Key Idea") or text.startswith("Avoid data leakage"):
        return True
    return False


def _find_upper_content_bound(
    page: pymupdf.Page,
    caption_y0: float,
    previous_figure_y1: float | None,
) -> float:
    """Find the vertical lower edge of the nearest non-figure block above caption_y0."""
    upper = 42.0  # Just below running header
    if previous_figure_y1 is not None and previous_figure_y1 < caption_y0:
        upper = max(upper, previous_figure_y1 + 4.0)

    # Check non-figure text blocks above this caption
    for block in page.get_text("dict")["blocks"]:
        if "lines" not in block:
            continue
        by1 = float(block["bbox"][3])
        if by1 >= caption_y0 - 2.0:
            continue
        if _is_body_or_header_block(block):
            upper = max(upper, by1 + 2.0)

    # Also check shaded callout boxes (navy, pale blue, amber — NOT white matplotlib plot backgrounds!)
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        r = drawing["rect"]
        if fill is None or r.y1 >= caption_y0 - 2.0 or r.y0 < 40.0:
            continue
        if fill[0] > 0.98 and fill[1] > 0.98 and fill[2] > 0.98:
            continue
        is_navy = abs(fill[0] - 0.12) < 0.04 and abs(fill[2] - 0.47) < 0.05
        is_def = abs(fill[0] - 0.96) < 0.02 and abs(fill[2] - 0.99) < 0.02
        is_worked = abs(fill[0] - 0.91) < 0.03 and abs(fill[2] - 0.97) < 0.03
        is_amber = abs(fill[0] - 0.99) < 0.02 and abs(fill[2] - 0.89) < 0.04
        if (is_navy or is_def or is_worked or is_amber) and r.width > 200.0 and r.height > 20.0:
            upper = max(upper, float(r.y1) + 2.0)

    return upper


def extract_figures_from_page(
    page: pymupdf.Page,
    page_num: int,
    section_map: dict[str, str],
    fallback_section: str,
    figures_dir: Path,
    saved_descriptions: dict[str, str] | None = None,
) -> list[ExtractedFigure]:
    """Detect all vector figures on a PDF page, crop 300-DPI PNGs, and return metadata."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_descriptions = saved_descriptions or {}

    captions: list[tuple[str, str, tuple[float, float, float, float]]] = []
    for block in page.get_text("dict")["blocks"]:
        if "lines" not in block:
            continue
        lines_text = [
            "".join(span["text"] for span in line["spans"])
            for line in block["lines"]
        ]
        joined = dehyphenate_lines(lines_text)
        m = CAPTION_RE.match(joined)
        if m and m.group(1) == "Figure":
            label = f"Figure {m.group(2)}"
            caption = m.group(3).strip()
            bb = tuple(float(v) for v in block["bbox"])
            captions.append((label, caption, bb))  # type: ignore[arg-type]

    captions.sort(key=lambda item: item[2][1])
    extracted: list[ExtractedFigure] = []
    prev_fig_y1: float | None = None

    for label, caption, cap_bbox in captions:
        upper_y = _find_upper_content_bound(page, cap_bbox[1], prev_fig_y1)

        # Union vector drawings and floating figure labels within [upper_y, cap_bbox[3]]
        ux0, uy0, ux1, uy1 = cap_bbox

        for drawing in page.get_drawings():
            r = drawing["rect"]
            # Ignore full-width running header rules
            if r.y0 < 40.0:
                continue
            if r.y0 >= (upper_y - 4.0) and r.y1 <= (cap_bbox[1] + 2.0):
                ux0 = min(ux0, float(r.x0))
                uy0 = min(uy0, float(r.y0))
                ux1 = max(ux1, float(r.x1))
                uy1 = max(uy1, float(r.y1))

        for block in page.get_text("dict")["blocks"]:
            if "lines" not in block:
                continue
            bx0, by0, bx1, by1 = (float(v) for v in block["bbox"])
            if by0 >= (upper_y - 2.0) and by1 <= (cap_bbox[3] + 1.0):
                if not _is_body_or_header_block(block) or (bx0, by0, bx1, by1) == cap_bbox:
                    ux0 = min(ux0, bx0)
                    uy0 = min(uy0, by0)
                    ux1 = max(ux1, bx1)
                    uy1 = max(uy1, by1)

        pad = 6.0
        clip_rect = pymupdf.Rect(
            max(24.0, ux0 - pad),
            max(40.0, uy0 - pad),
            min(float(page.rect.width) - 24.0, ux1 + pad),
            min(float(page.rect.height) - 40.0, uy1 + pad),
        )

        safe_name = label.replace(" ", "_").replace(".", "_") + ".png"
        out_path = figures_dir / safe_name
        pix = page.get_pixmap(clip=clip_rect, dpi=300)
        pix.save(str(out_path))

        section = resolve_section_by_code(label, section_map, fallback_section)
        extracted.append(
            ExtractedFigure(
                label=label,
                caption=caption,
                section=section,
                page=page_num,
                image_path=str(out_path),
                bbox=(clip_rect.x0, clip_rect.y0, clip_rect.x1, clip_rect.y1),
                description=saved_descriptions.get(label, ""),
            )
        )
        prev_fig_y1 = cap_bbox[3]

    return extracted


def load_saved_figure_descriptions(descriptions_path: Path) -> dict[str, str]:
    """Load committed figure descriptions JSON if it exists."""
    if not descriptions_path.exists():
        return {}
    raw = json.loads(descriptions_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    return {}


def transcribe_figures_with_gemini(
    figures: list[ExtractedFigure],
    api_key: str,
    model_name: str,
    output_path: Path,
) -> dict[str, str]:
    """Transcribe cropped vector figures into searchable text using Gemini Vision."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required to refresh figure descriptions.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    descriptions: dict[str, str] = {}
    for fig in figures:
        img_bytes = Path(fig.image_path).read_bytes()
        prompt = (
            f"You are transcribing {fig.label} from section '{fig.section}' "
            f"(PDF page {fig.page}) of a Machine Learning textbook.\n"
            f"Caption: {fig.caption}\n\n"
            "Write a clear, precise, searchable textual description of everything shown in "
            "this figure so a question-answering system can answer questions about facts "
            "that only appear inside the figure. Include:\n"
            "1. Diagram or plot type.\n"
            "2. Every text label, node, arrow/branch rule, decision threshold, legend item, "
            "equation, axis label, numeric value, and highlighted marker verbatim.\n"
            "3. A concise 1-2 sentence conceptual takeaway."
        )
        response = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        descriptions[fig.label] = (response.text or "").strip()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(descriptions, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return descriptions
