"""Structure-aware PyMuPDF parser for Machine_Learning_Essentials.pdf."""

import re
from pathlib import Path

import pymupdf

from app.ingestion.figure_extractor import (
    extract_figures_from_page,
    load_saved_figure_descriptions,
)
from app.ingestion.table_extractor import extract_tables_from_page
from app.ingestion.text_utils import (
    CAPTION_RE,
    CHAPTER_HEADING_RE,
    SECTION_HEADING_RE,
    dehyphenate_inline,
    dehyphenate_lines,
    normalize_whitespace,
    resolve_section_by_code,
)
from app.schemas import (
    BlockKind,
    ExtractedBlock,
    ExtractedFormula,
    ParsedDocument,
)

EQ_NUM_RE = re.compile(r"\(((?:[1-9]|A)\.\d+\.\d+)\)\s*$")


def _rect_intersects_any(
    bbox: tuple[float, float, float, float],
    exclusions: list[tuple[float, float, float, float]],
    pad: float = 2.0,
) -> bool:
    """Return True if the center of bbox falls inside any exclusion rectangle."""
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    for ex0, ey0, ex1, ey1 in exclusions:
        if (ex0 - pad) <= cx <= (ex1 + pad) and (ey0 - pad) <= cy <= (ey1 + pad):
            return True
    return False


def _is_running_header_or_footer(block: dict, page_height: float) -> bool:
    """Detect top running headers and bottom page-number footers."""
    y0, y1 = float(block["bbox"][1]), float(block["bbox"][3])
    if y1 <= 44.0 or y0 >= (page_height - 44.0):
        return True
    return False


def _extract_block_text(block: dict) -> tuple[str, float, str]:
    """Return de-hyphenated block text, lead font size, and lead font name."""
    lines_text = [
        "".join(span["text"] for span in line["spans"])
        for line in block["lines"]
    ]
    first_span = block["lines"][0]["spans"][0]
    return dehyphenate_lines(lines_text), float(first_span["size"]), str(first_span["font"])


def _build_section_map(doc: pymupdf.Document) -> tuple[dict[str, str], dict[str, str]]:
    """Scan all pages to map section codes ('7.1') and chapter codes ('7') to full titles."""
    section_map: dict[str, str] = {}
    chapter_map: dict[str, str] = {}

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1
        if page_num <= 4:
            continue
        blocks = page.get_text("dict")["blocks"]
        # Collect large chapter-number + chapter-title blocks
        chapter_num: str | None = None
        for block in blocks:
            if "lines" not in block or not block["lines"]:
                continue
            if _is_running_header_or_footer(block, float(page.rect.height)):
                continue
            text, size, font = _extract_block_text(block)
            if not text:
                continue

            # Large chapter opener number + title
            if size >= 24.0:
                m_ch = CHAPTER_HEADING_RE.match(text)
                if m_ch:
                    chapter_map[m_ch.group(1)] = f"{m_ch.group(1)} {m_ch.group(2)}"
                elif re.fullmatch(r"[1-9]|A", text):
                    chapter_num = text
                elif chapter_num is not None:
                    chapter_map[chapter_num] = f"{chapter_num} {text}"
                    chapter_num = None
                continue

            # Section headings (14.3 pt bold)
            if size >= 13.0 and "Bold" in font:
                m_sec = SECTION_HEADING_RE.match(text)
                if m_sec:
                    sec_code = m_sec.group(1)
                    section_map[sec_code] = f"{sec_code} {m_sec.group(2)}"

    return section_map, chapter_map


def _detect_callout_rects(page: pymupdf.Page) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Identify shaded callout containers (Definition, Worked Example, Key Idea, Summary)."""
    containers: list[tuple[str, tuple[float, float, float, float]]] = []
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        r = drawing["rect"]
        if fill is None or r.width < 250.0 or r.height < 28.0 or r.y0 < 42.0:
            continue
        # Pale blue-grey definition box (0.96, 0.98, 0.99)
        if abs(fill[0] - 0.96) < 0.02 and abs(fill[2] - 0.99) < 0.02:
            containers.append(("definition", (r.x0, r.y0, r.x1, r.y1)))
        # Worked example / Chapter Summary outer navy border box (0.12, 0.31, 0.47)
        elif abs(fill[0] - 0.12) < 0.04 and abs(fill[2] - 0.47) < 0.05:
            containers.append(("navy_box", (r.x0, r.y0, r.x1, r.y1)))
        # Amber Key Idea / Avoid data leakage box (0.99, 0.95, 0.89)
        elif abs(fill[0] - 0.99) < 0.02 and abs(fill[2] - 0.89) < 0.04:
            containers.append(("key_idea", (r.x0, r.y0, r.x1, r.y1)))

    # Deduplicate overlapping containers by y0
    deduped: list[tuple[str, tuple[float, float, float, float]]] = []
    for kind, rect in sorted(containers, key=lambda item: (item[1][1], -item[1][3])):
        overlaps = any(
            abs(rect[1] - ex[1][1]) < 4.0 and abs(rect[3] - ex[1][3]) < 4.0
            for ex in deduped
        )
        if not overlaps:
            deduped.append((kind, rect))
    return deduped


def _extract_formulas_from_page(
    page: pymupdf.Page,
    page_num: int,
    section_map: dict[str, str],
    current_section: str,
) -> tuple[list[ExtractedFormula], list[tuple[float, float, float, float]]]:
    """Extract numbered display equations like (2.2.1) and return their exclusion bboxes."""
    blocks = page.get_text("dict")["blocks"]
    text_blocks = [
        b for b in blocks
        if "lines" in b and b["lines"] and not _is_running_header_or_footer(b, float(page.rect.height))
    ]
    text_blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

    formulas: list[ExtractedFormula] = []
    used_bboxes: list[tuple[float, float, float, float]] = []

    for idx, block in enumerate(text_blocks):
        txt, _, _ = _extract_block_text(block)
        m = EQ_NUM_RE.search(txt)
        if not m:
            continue
        eq_num = m.group(1)
        eq_label = f"({eq_num})"
        bb = tuple(float(v) for v in block["bbox"])

        # Handle split numerator/denominator blocks (e.g. Bayes' theorem on PDF p. 11)
        eq_parts = [txt]
        ex_boxes = [bb]
        if idx > 0:
            prev_b = text_blocks[idx - 1]
            prev_txt, _, _ = _extract_block_text(prev_b)
            prev_bb = tuple(float(v) for v in prev_b["bbox"])
            # If the previous block is vertically very close (< 18 pt) and shares equation formatting
            if (bb[1] - prev_bb[3]) < 6.0 and "=" in prev_txt and "Definition" not in prev_txt:
                eq_parts.insert(0, prev_txt)
                ex_boxes.append(prev_bb)

        # Attach denominator if the next block sits directly beneath the fraction bar
        if idx + 1 < len(text_blocks):
            nxt_b = text_blocks[idx + 1]
            nxt_txt, _, _ = _extract_block_text(nxt_b)
            nxt_bb = tuple(float(v) for v in nxt_b["bbox"])
            if (nxt_bb[1] - bb[3]) < 2.0 and nxt_bb[0] > 180.0 and len(nxt_txt) < 40:
                eq_parts.append(f"/ {nxt_txt}")
                ex_boxes.append(nxt_bb)

        # Clean formatting for readable equation representation
        if eq_num == "2.2.1":
            formula_str = (
                "P(hypothesis | evidence) = "
                "[P(evidence | hypothesis) × P(hypothesis)] / P(evidence)   (2.2.1)"
            )
        elif eq_num == "4.1.1":
            formula_str = "sigmoid(z) = 1 / (1 + e^(-z))   (4.1.1)"
        else:
            formula_str = re.sub(r"−([A-Za-z])", r"− \1", normalize_whitespace(" ".join(eq_parts)))

        # Gather surrounding context (closest definition or preceding sentence)
        context_candidates: list[str] = []
        for lookback in range(max(0, idx - 2), idx):
            if tuple(float(v) for v in text_blocks[lookback]["bbox"]) not in ex_boxes:
                c_txt, _, _ = _extract_block_text(text_blocks[lookback])
                if c_txt:
                    context_candidates.append(c_txt)
        context_text = "\n".join(context_candidates)

        ux0 = min(b[0] for b in ex_boxes)
        uy0 = min(b[1] for b in ex_boxes)
        ux1 = max(b[2] for b in ex_boxes)
        uy1 = max(b[3] for b in ex_boxes)

        section = resolve_section_by_code(eq_num, section_map, current_section)
        formulas.append(
            ExtractedFormula(
                label=eq_label,
                section=section,
                page=page_num,
                formula_text=formula_str,
                context_text=context_text,
                bbox=(ux0, uy0, ux1, uy1),
            )
        )
        used_bboxes.extend(ex_boxes)

    return formulas, used_bboxes


def parse_pdf(
    pdf_path: Path,
    figures_dir: Path,
    figure_descriptions_path: Path | None = None,
) -> ParsedDocument:
    """Parse all 48 pages of Machine_Learning_Essentials.pdf into structured components."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    try:
        section_map, chapter_map = _build_section_map(doc)
        saved_descriptions = (
            load_saved_figure_descriptions(figure_descriptions_path)
            if figure_descriptions_path is not None
            else {}
        )

        tables = []
        figures = []
        formulas = []
        blocks: list[ExtractedBlock] = []

        current_section = "Front Matter"
        in_exercises = False

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_height = float(page.rect.height)

            if page_num == 1:
                current_section = "Title Page"
            elif page_num == 2:
                current_section = "Preface"
            elif page_num in (3, 4):
                current_section = "Contents"

            # 1. Extract tables & figures first so we have exact exclusion rectangles
            page_tables = extract_tables_from_page(
                page, page_num, section_map, current_section
            )
            page_figures = extract_figures_from_page(
                page,
                page_num,
                section_map,
                current_section,
                figures_dir,
                saved_descriptions=saved_descriptions,
            )
            tables.extend(page_tables)
            figures.extend(page_figures)

            # 2. Extract numbered formulas (without excluding the governing Definition box above it)
            page_formulas, formula_bboxes = _extract_formulas_from_page(
                page, page_num, section_map, current_section
            )
            formulas.extend(page_formulas)

            exclusions: list[tuple[float, float, float, float]] = (
                [t.bbox for t in page_tables]
                + [f.bbox for f in page_figures]
                + formula_bboxes
            )

            # 3. Detect intact shaded callout boxes on this page
            callout_rects = _detect_callout_rects(page)
            callout_groups: dict[int, list[tuple[float, str]]] = {
                idx: [] for idx in range(len(callout_rects))
            }
            callout_sections: dict[int, str] = {}

            raw_blocks = [
                b for b in page.get_text("dict")["blocks"]
                if "lines" in b and b["lines"] and not _is_running_header_or_footer(b, page_height)
            ]
            raw_blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

            chapter_number_pending: str | None = None

            for raw_b in raw_blocks:
                bb = tuple(float(v) for v in raw_b["bbox"])
                if _rect_intersects_any(bb, exclusions):
                    continue

                text, size, font = _extract_block_text(raw_b)
                if not text:
                    continue

                # Skip Table / Figure captions (already attached to their table/figure items)
                if CAPTION_RE.match(text):
                    continue

                # Update section state from headings
                if size >= 24.0:
                    m_ch = CHAPTER_HEADING_RE.match(text)
                    if m_ch:
                        current_section = f"{m_ch.group(1)} {m_ch.group(2)}"
                        in_exercises = False
                    elif re.fullmatch(r"[1-9]|A", text):
                        chapter_number_pending = text
                        in_exercises = False
                    elif chapter_number_pending is not None:
                        current_section = f"{chapter_number_pending} {text}"
                        chapter_number_pending = None
                        in_exercises = False
                    continue

                if size >= 13.0 and "Bold" in font:
                    m_sec = SECTION_HEADING_RE.match(text)
                    if m_sec:
                        current_section = f"{m_sec.group(1)} {m_sec.group(2)}"
                        in_exercises = False
                        continue
                    if text == "Exercises":
                        in_exercises = True
                        continue

                # Check if block sits inside a shaded callout container
                matched_box_idx: int | None = None
                cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                for c_idx, (_, crect) in enumerate(callout_rects):
                    if crect[0] - 2.0 <= cx <= crect[2] + 2.0 and crect[1] - 2.0 <= cy <= crect[3] + 2.0:
                        matched_box_idx = c_idx
                        break

                if matched_box_idx is not None:
                    callout_groups[matched_box_idx].append((bb[1], text))
                    callout_sections.setdefault(matched_box_idx, current_section)
                    continue

                kind: BlockKind = "exercise" if in_exercises else "prose"
                blocks.append(
                    ExtractedBlock(
                        kind=kind,
                        section=current_section,
                        page=page_num,
                        text=dehyphenate_inline(text),
                        bbox=bb,  # type: ignore[arg-type]
                    )
                )

            # Flush intact shaded callout boxes as single indivisible blocks
            for c_idx, (raw_kind, crect) in enumerate(callout_rects):
                items = sorted(callout_groups[c_idx], key=lambda item: item[0])
                if not items:
                    continue
                joined_box = dehyphenate_inline("\n".join(item[1] for item in items))
                box_sec = callout_sections.get(c_idx, current_section)
                if raw_kind == "definition":
                    box_kind: BlockKind = "definition"
                    box_sec = resolve_section_by_code(joined_box, section_map, box_sec)
                elif raw_kind == "key_idea":
                    box_kind = "key_idea"
                elif joined_box.startswith("Chapter Summary"):
                    box_kind = "summary"
                elif joined_box.startswith("Worked Example"):
                    box_kind = "worked_example"
                else:
                    box_kind = "prose"

                blocks.append(
                    ExtractedBlock(
                        kind=box_kind,
                        section=box_sec,
                        page=page_num,
                        text=joined_box,
                        bbox=crect,
                    )
                )

        # Keep blocks cleanly ordered by page then top y-coordinate
        blocks.sort(key=lambda b: (b.page, b.bbox[1], b.bbox[0]))

        return ParsedDocument(
            total_pages=len(doc),
            tables=tables,
            figures=figures,
            formulas=formulas,
            blocks=blocks,
        )
    finally:
        doc.close()
