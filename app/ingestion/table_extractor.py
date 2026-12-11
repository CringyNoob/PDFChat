"""LaTeX booktabs & 2x2 confusion matrix table extractor for Machine_Learning_Essentials.pdf."""

import re

import pymupdf

from app.ingestion.text_utils import (
    CAPTION_RE,
    dehyphenate_inline,
    dehyphenate_lines,
    normalize_whitespace,
    resolve_section_by_code,
)
from app.schemas import ExtractedTable


def _extract_caption_blocks(page: pymupdf.Page) -> list[tuple[str, str, tuple[float, float, float, float]]]:
    """Return all Table X.Y.Z captions on a page with their bbox."""
    results: list[tuple[str, str, tuple[float, float, float, float]]] = []
    for block in page.get_text("dict")["blocks"]:
        if "lines" not in block:
            continue
        lines_text = [
            "".join(span["text"] for span in line["spans"])
            for line in block["lines"]
        ]
        joined = dehyphenate_lines(lines_text)
        m = CAPTION_RE.match(joined)
        if m and m.group(1) == "Table":
            label = f"Table {m.group(2)}"
            caption = m.group(3).strip()
            bb = tuple(float(v) for v in block["bbox"])
            results.append((label, caption, bb))  # type: ignore[arg-type]
    return results


def _find_booktabs_rules(
    page: pymupdf.Page,
    caption_y1: float,
) -> list[pymupdf.Rect]:
    """Find horizontal rules below a table caption ordered top-to-bottom."""
    candidates: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        r = drawing["rect"]
        if r.height < 2.5 and r.width > 80 and (caption_y1 - 2.0) <= r.y0 <= (caption_y1 + 260.0):
            candidates.append(r)
    candidates.sort(key=lambda r: r.y0)
    # Deduplicate near-identical overlapping lines
    deduped: list[pymupdf.Rect] = []
    for r in candidates:
        if not deduped or abs(r.y0 - deduped[-1].y0) > 3.0:
            deduped.append(r)
    return deduped


def _extract_words_in_rect(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> list[tuple[float, float, float, float, str]]:
    """Return words whose centers fall inside the specified rectangle."""
    words: list[tuple[float, float, float, float, str]] = []
    for w in page.get_text("words"):
        wx0, wy0, wx1, wy1, text = w[0], w[1], w[2], w[3], w[4]
        cx = 0.5 * (wx0 + wx1)
        cy = 0.5 * (wy0 + wy1)
        if (x0 - 4.0) <= cx <= (x1 + 4.0) and y0 <= cy <= y1:
            words.append((wx0, wy0, wx1, wy1, normalize_whitespace(text)))
    return [w for w in words if w[4]]


def _group_words_into_lines(
    words: list[tuple[float, float, float, float, str]],
    y_tol: float = 3.5,
) -> list[list[tuple[float, float, float, float, str]]]:
    """Group words into horizontal visual lines sorted top-to-bottom, left-to-right."""
    if not words:
        return []
    sorted_words = sorted(words, key=lambda w: (round(w[1], 1), w[0]))
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for w in sorted_words:
        if not lines:
            lines.append([w])
            continue
        prev_y = sum(item[1] for item in lines[-1]) / len(lines[-1])
        if abs(w[1] - prev_y) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w[0])
    return lines


def _infer_column_starts(
    header_words: list[tuple[float, float, float, float, str]],
    body_words: list[tuple[float, float, float, float, str]],
    table_x0: float,
    table_x1: float,
) -> list[float]:
    """Infer column left-edge x-boundaries via 1D all-word gutter projection."""
    all_words = header_words + body_words
    ivs = sorted((w[0], w[2]) for w in all_words)
    merged: list[list[float]] = []
    for x0, x1 in ivs:
        if not merged or x0 > merged[-1][1] + 9.5:
            merged.append([x0, x1])
        else:
            merged[-1][1] = max(merged[-1][1], x1)

    # Merge any header-only orphan slice (zero body words inside it, e.g. 'to' in Table A.1.1)
    # into its closest neighboring interval.
    cleaned: list[list[float]] = []
    for iv in merged:
        has_body = any(
            (iv[0] - 1.0) <= 0.5 * (w[0] + w[2]) <= (iv[1] + 1.0)
            for w in body_words
        )
        if not has_body and cleaned:
            cleaned[-1][1] = max(cleaned[-1][1], iv[1])
        else:
            cleaned.append(iv)

    if len(cleaned) <= 1:
        return [table_x0 - 5.0]

    boundaries = [table_x0 - 5.0]
    for idx in range(1, len(cleaned)):
        boundaries.append(0.5 * (cleaned[idx - 1][1] + cleaned[idx][0]))
    return boundaries


def _assign_column(wx0: float, boundaries: list[float]) -> int:
    """Return 0-based column index for a word starting at wx0."""
    col_idx = 0
    for idx, bound in enumerate(boundaries):
        if wx0 >= bound:
            col_idx = idx
    return col_idx


def _reconstruct_booktabs_table(
    page: pymupdf.Page,
    label: str,
    caption: str,
    toprule: pymupdf.Rect,
    midrule: pymupdf.Rect,
    bottomrule: pymupdf.Rect,
) -> tuple[str, tuple[float, float, float, float]]:
    """Reconstruct a LaTeX booktabs table into clean GitHub-Flavored Markdown."""
    x0, x1 = toprule.x0, toprule.x1
    header_words = _extract_words_in_rect(page, x0, toprule.y0, x1, midrule.y0)
    body_words = _extract_words_in_rect(page, x0, midrule.y0, x1, bottomrule.y0)

    boundaries = _infer_column_starts(header_words, body_words, x0, x1)
    ncols = len(boundaries)

    # Assemble header row
    header_lines = _group_words_into_lines(header_words)
    header_cells: list[list[str]] = [[] for _ in range(ncols)]
    for line in header_lines:
        row_tokens: list[list[str]] = [[] for _ in range(ncols)]
        for w in line:
            c = _assign_column(w[0], boundaries)
            row_tokens[c].append(w[4])
        for c in range(ncols):
            if row_tokens[c]:
                header_cells[c].append(" ".join(row_tokens[c]))

    headers = [dehyphenate_lines(parts) if parts else "" for parts in header_cells]
    if headers and not headers[0]:
        headers[0] = "Property"

    # Assemble body lines into logical rows.
    # Heuristic: column 0 is non-empty at the start of every logical row in all 14 booktabs tables,
    # EXCEPT when column 0 itself wraps across multiple lines (e.g., Table A.1.1 "Linear / logistic re-\ngression").
    # Look at vertical spacing between lines: logical row gaps are slightly larger OR col0 is capitalized/starts a new entry,
    # whereas wrapped continuations happen within ~10.5 pt vertical distance and/or follow an open hyphen or lowercase/short wrap.
    body_lines = _group_words_into_lines(body_words)
    logical_rows: list[list[list[str]]] = []
    prev_line_y: float | None = None

    # Compute typical line-to-line vertical step inside body to distinguish wrapped lines vs new rows
    line_ys = [sum(w[1] for w in line) / len(line) for line in body_lines]
    diffs = [line_ys[i] - line_ys[i - 1] for i in range(1, len(line_ys))]
    # Check whether col0 wraps in this table: if any line has empty col0, col0 anchor reliably marks new rows;
    # otherwise (e.g. Table A.1.1 / 1.3.1 / 9.3.1 where col0 wraps AND other cols wrap), check if prev col0 ended with '-' or incomplete phrase.
    has_empty_col0 = any(
        not any(_assign_column(w[0], boundaries) == 0 for w in line)
        for line in body_lines
    )

    for idx, line in enumerate(body_lines):
        cur_y = line_ys[idx]
        row_tokens = [[] for _ in range(ncols)]
        for w in line:
            c = _assign_column(w[0], boundaries)
            row_tokens[c].append(w[4])

        col0_text = " ".join(row_tokens[0]).strip()
        is_new_row = False
        if not logical_rows:
            is_new_row = True
        elif not col0_text:
            # Continuation line where column 0 is blank -> definitely continuation of previous row
            is_new_row = False
        else:
            prev_col0_parts = logical_rows[-1][0]
            prev_col0_last = prev_col0_parts[-1] if prev_col0_parts else ""
            # Check vertical gap or clear wrapped col0 patterns
            y_gap = cur_y - (prev_line_y or cur_y)
            if prev_col0_last.endswith("-"):
                is_new_row = False
            elif col0_text in {"analysis", "tion", "ples", "ties", "bours", "gression"}:
                is_new_row = False
            elif col0_text == "tanh" or col0_text.startswith(("k-", "k ")):
                is_new_row = True
            elif col0_text[0].islower():
                is_new_row = False
            elif has_empty_col0 and prev_col0_last and col0_text[0].isupper() and y_gap >= 9.5:
                is_new_row = True
            else:
                is_new_row = True

        if is_new_row:
            logical_rows.append([[ " ".join(t) ] if t else [] for t in row_tokens])
        else:
            for c in range(ncols):
                if row_tokens[c]:
                    logical_rows[-1][c].append(" ".join(row_tokens[c]))

        prev_line_y = cur_y

    # Special refinement: if column 0 has two words wrapped where second line starts lowercase (handled above),
    # check Table 4.4.1 "Can create new exam-\nples" / "Missing feature values", Table 6.1.1 / 7.3.1 / 9.3.1 / A.1.1.
    # Also check Table 5.5.1 where Diagnosis col1 has "(high bias)" on line 2 and col0 is empty -> handled by `not col0_text`!
    formatted_rows: list[list[str]] = []
    for row in logical_rows:
        formatted_rows.append([dehyphenate_lines(parts) if parts else "" for parts in row])

    lines_md = [
        f"**{label}.** {caption}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in formatted_rows:
        lines_md.append("| " + " | ".join(r) + " |")

    bbox = (float(x0), float(toprule.y0 - 2.0), float(x1), float(bottomrule.y1 + 2.0))
    return "\n".join(lines_md), bbox


def _reconstruct_confusion_matrix_5_3_1(
    page: pymupdf.Page,
    label: str,
    caption: str,
    caption_y1: float,
) -> tuple[str, tuple[float, float, float, float]]:
    """Reconstruct Table 5.3.1 (2x2 binary confusion matrix with rotated 'Actual' label)."""
    # Extract words in the table region below the caption (within ~90 pt)
    words = _extract_words_in_rect(page, 120.0, caption_y1 + 2.0, 400.0, caption_y1 + 85.0)
    # Build structured Markdown representation preserving Actual x Predicted semantics
    actual_pos_pred_pos = "True positive (TP)"
    actual_pos_pred_neg = "False negative (FN)"
    actual_neg_pred_pos = "False positive (FP)"
    actual_neg_pred_neg = "True negative (TN)"

    # Verify extracted words contain expected tokens; fallback cleanly if layout differs
    joined = " ".join(w[4] for w in words)
    if "TP" in joined and "FN" in joined and "FP" in joined and "TN" in joined:
        md = "\n".join(
            [
                f"**{label}.** {caption}",
                "",
                "| Actual \\ Predicted | Predicted: Positive | Predicted: Negative |",
                "| --- | --- | --- |",
                f"| **Actual: Positive** | {actual_pos_pred_pos} | {actual_pos_pred_neg} |",
                f"| **Actual: Negative** | {actual_neg_pred_pos} | {actual_neg_pred_neg} |",
            ]
        )
    else:
        md = f"**{label}.** {caption}\n\n{dehyphenate_inline(joined)}"

    xs = [w[0] for w in words] + [w[2] for w in words]
    ys = [w[1] for w in words] + [w[3] for w in words]
    bbox = (min(xs) - 4.0, min(ys) - 4.0, max(xs) + 4.0, max(ys) + 4.0)
    return md, bbox


def extract_tables_from_page(
    page: pymupdf.Page,
    page_num: int,
    section_map: dict[str, str],
    fallback_section: str,
) -> list[ExtractedTable]:
    """Extract all structured tables on a single PDF page."""
    captions = _extract_caption_blocks(page)
    extracted: list[ExtractedTable] = []

    for label, caption, cap_bbox in captions:
        rules = _find_booktabs_rules(page, cap_bbox[3])
        section = resolve_section_by_code(label, section_map, fallback_section)

        if label == "Table 5.3.1" or len(rules) < 3:
            markdown, body_bbox = _reconstruct_confusion_matrix_5_3_1(
                page, label, caption, cap_bbox[3]
            )
        else:
            markdown, body_bbox = _reconstruct_booktabs_table(
                page, label, caption, rules[0], rules[1], rules[2]
            )

        full_bbox = (
            min(cap_bbox[0], body_bbox[0]) - 2.0,
            cap_bbox[1] - 2.0,
            max(cap_bbox[2], body_bbox[2]) + 2.0,
            max(cap_bbox[3], body_bbox[3]) + 2.0,
        )
        extracted.append(
            ExtractedTable(
                label=label,
                caption=caption,
                section=section,
                page=page_num,
                markdown=markdown,
                bbox=full_bbox,
            )
        )

    return extracted
