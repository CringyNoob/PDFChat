"""Unit tests verifying atomic structure-preserving chunking and figure descriptions."""

import json

from app.config import get_settings
from app.ingestion.chunker import build_chunks
from app.ingestion.pdf_parser import parse_pdf


def test_build_chunks_preserves_atomic_units_and_metadata() -> None:
    settings = get_settings()
    descriptions = json.loads(
        settings.figure_descriptions_path.read_text(encoding="utf-8")
    )
    assert len(descriptions) == 18

    parsed = parse_pdf(
        pdf_path=settings.pdf_full_path,
        figures_dir=settings.figures_dir,
        figure_descriptions_path=settings.figure_descriptions_path,
    )
    chunks = build_chunks(parsed)

    table_chunks = [c for c in chunks if c.type == "table"]
    figure_chunks = [c for c in chunks if c.type == "figure"]
    formula_chunks = [c for c in chunks if c.type == "formula"]
    text_chunks = [c for c in chunks if c.type == "text"]

    assert len(table_chunks) == 15
    assert len(figure_chunks) == 18
    assert len(formula_chunks) == 4
    assert len(text_chunks) > 40

    # Option B formula labels
    assert {c.label for c in formula_chunks} == {
        "(2.2.1)",
        "(2.3.1)",
        "(3.1.1)",
        "(4.1.1)",
    }

    # Check figure-only facts preserved inside figure chunks
    fig_map = {c.label: c for c in figure_chunks}
    assert "Debt ratio above 0.45?" in fig_map["Figure 7.1.1"].raw_content
    assert "1.91x + 3.43" in fig_map["Figure 3.2.1"].raw_content
    assert "AUC=0.95" in fig_map["Figure 5.3.1"].raw_content
    assert "46 parameters" in fig_map["Figure 8.1.1"].raw_content

    # House-price worked example must sit intact in a single PDF p. 16 chunk
    p16_house = [
        c for c in text_chunks
        if c.page == 16 and "Worked Example: Reading a fitted model" in c.raw_content
    ]
    assert len(p16_house) == 1
    assert "intercept of 40" in p16_house[0].raw_content
    assert "weight of 2.1" in p16_house[0].raw_content
    assert "−1.5" in p16_house[0].raw_content

    # Every chunk has valid 1..48 page and non-empty section
    for chunk in chunks:
        assert 1 <= chunk.page <= 48
        assert chunk.section
        assert f"PDF Page: {chunk.page}" in chunk.text
