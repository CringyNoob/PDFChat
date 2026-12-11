"""Structure-preserving atomic and page-bounded chunker."""

from app.schemas import DocumentChunk, ExtractedBlock, ParsedDocument

INDIVISIBLE_KINDS = {"definition", "worked_example", "key_idea", "summary"}


def format_chunk_text(
    raw_content: str,
    section: str,
    page: int,
    chunk_type: str,
    label: str,
) -> str:
    """Prepend structured metadata header to chunk text for indexing and grounding."""
    label_str = label if label else "none"
    header = (
        f"[Section: {section} | PDF Page: {page} | "
        f"Type: {chunk_type} | Label: {label_str}]"
    )
    return f"{header}\n{raw_content}"


def _is_indivisible_block(block: ExtractedBlock) -> bool:
    """Return True if block must never be split or merged into mixed prose."""
    if block.kind in INDIVISIBLE_KINDS:
        return True
    if block.text.startswith(
        ("Definition ", "Worked Example:", "Key Idea", "Avoid data leakage", "Chapter Summary")
    ):
        return True
    return False


def build_chunks(
    parsed: ParsedDocument,
    max_prose_chars: int = 1600,
) -> list[DocumentChunk]:
    """Convert ParsedDocument into atomic tables/figures/formulas/examples and page-bounded prose chunks."""
    chunks: list[DocumentChunk] = []

    # 1. Atomic Table chunks (1 complete Markdown table = 1 chunk)
    for idx, table in enumerate(parsed.tables, 1):
        raw = table.markdown.strip()
        chunks.append(
            DocumentChunk(
                chunk_id=f"table_{idx:02d}_{table.label.replace(' ', '_').replace('.', '_')}",
                text=format_chunk_text(raw, table.section, table.page, "table", table.label),
                raw_content=raw,
                section=table.section,
                page=table.page,
                type="table",
                label=table.label,
            )
        )

    # 2. Atomic Figure chunks (caption + searchable vision description = 1 chunk)
    for idx, fig in enumerate(parsed.figures, 1):
        desc = fig.description.strip()
        if desc:
            raw = f"{fig.label}. {fig.caption}\n\nFigure Details:\n{desc}"
        else:
            raw = f"{fig.label}. {fig.caption}"
        chunks.append(
            DocumentChunk(
                chunk_id=f"figure_{idx:02d}_{fig.label.replace(' ', '_').replace('.', '_')}",
                text=format_chunk_text(raw, fig.section, fig.page, "figure", fig.label),
                raw_content=raw,
                section=fig.section,
                page=fig.page,
                type="figure",
                label=fig.label,
            )
        )

    # 3. Atomic Formula chunks (Option B label: e.g. "(2.2.1)" or "" if unnumbered)
    for idx, eq in enumerate(parsed.formulas, 1):
        parts = [f"Formula {eq.label}: {eq.formula_text}".strip()]
        if eq.context_text.strip():
            parts.append(f"Context:\n{eq.context_text.strip()}")
        raw = "\n\n".join(parts)
        chunks.append(
            DocumentChunk(
                chunk_id=f"formula_{idx:02d}_{eq.label.strip('()').replace('.', '_') or 'unnumbered'}",
                text=format_chunk_text(raw, eq.section, eq.page, "formula", eq.label),
                raw_content=raw,
                section=eq.section,
                page=eq.page,
                type="formula",
                label=eq.label,
            )
        )

    # 4. Atomic Worked Examples + Bounded (page, section) Prose / Callout chunks
    # Group blocks strictly by (page, section) so a chunk never crosses a page or section boundary.
    grouped_blocks: list[tuple[tuple[int, str], list[ExtractedBlock]]] = []
    for block in parsed.blocks:
        key = (block.page, block.section)
        if not grouped_blocks or grouped_blocks[-1][0] != key:
            grouped_blocks.append((key, [block]))
        else:
            grouped_blocks[-1][1].append(block)

    text_counter = 0
    for (page, section), group in grouped_blocks:
        prose_buffer: list[ExtractedBlock] = []

        def _flush_prose() -> None:
            nonlocal text_counter
            if not prose_buffer:
                return
            # Pack blocks up to max_prose_chars; if exceeding, emit with 1-block overlap
            start = 0
            while start < len(prose_buffer):
                cur_blocks: list[ExtractedBlock] = []
                cur_len = 0
                idx = start
                while idx < len(prose_buffer):
                    blk = prose_buffer[idx]
                    add_len = len(blk.text) + (2 if cur_blocks else 0)
                    if cur_blocks and (cur_len + add_len) > max_prose_chars:
                        break
                    cur_blocks.append(blk)
                    cur_len += add_len
                    idx += 1

                text_counter += 1
                raw = "\n\n".join(b.text for b in cur_blocks)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"text_{text_counter:03d}_p{page:02d}",
                        text=format_chunk_text(raw, section, page, "text", ""),
                        raw_content=raw,
                        section=section,
                        page=page,
                        type="text",
                        label="",
                    )
                )
                if idx >= len(prose_buffer):
                    break
                # 1-block overlap when splitting within the same (page, section)
                start = max(start + 1, idx - 1)
            prose_buffer.clear()

        for block in group:
            if block.kind == "worked_example" or block.text.startswith("Worked Example:"):
                # Keep Worked Examples strictly isolated so calculations retrieve cleanly
                _flush_prose()
                text_counter += 1
                raw = block.text.strip()
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"example_{text_counter:03d}_p{page:02d}",
                        text=format_chunk_text(raw, section, page, "text", ""),
                        raw_content=raw,
                        section=section,
                        page=page,
                        type="text",
                        label="",
                    )
                )
            elif _is_indivisible_block(block):
                # Never split a definition, key idea, or summary across chunks
                cur_len = sum(len(b.text) + 2 for b in prose_buffer)
                if prose_buffer and (cur_len + len(block.text)) > max_prose_chars:
                    _flush_prose()
                prose_buffer.append(block)
            else:
                prose_buffer.append(block)

        _flush_prose()

    return chunks
