"""Automated extraction tests verifying all 15 tables, 18 figures, 4 formulas, and PDF pages."""

from pathlib import Path

import pymupdf

from app.config import get_settings
from app.ingestion.pdf_parser import parse_pdf


def test_full_pdf_extraction_counts_and_ground_truth() -> None:
    settings = get_settings()
    parsed = parse_pdf(
        pdf_path=settings.pdf_full_path,
        figures_dir=settings.figures_dir,
        figure_descriptions_path=settings.figure_descriptions_path,
    )

    assert parsed.total_pages == 48
    assert len(parsed.tables) == 15
    assert len(parsed.figures) == 18
    assert len(parsed.formulas) == 4

    # Verify key Table labels, PDF pages, sections, and row/column integrity
    tables_by_label = {t.label: t for t in parsed.tables}
    assert tables_by_label["Table A.1.1"].page == 47
    assert tables_by_label["Table A.1.1"].section == "A.1 Algorithm Selection Guide"
    assert "k-nearest neighbours" in tables_by_label["Table A.1.1"].markdown
    assert "Kernel SVM" in tables_by_label["Table A.1.1"].markdown
    assert "slow" in tables_by_label["Table A.1.1"].markdown

    assert tables_by_label["Table 3.5.1"].page == 18
    assert tables_by_label["Table 3.5.1"].section == "3.5 Regularisation"
    assert "Ridge" in tables_by_label["Table 3.5.1"].markdown
    assert "Lasso" in tables_by_label["Table 3.5.1"].markdown
    assert "Sets weights exactly to zero" in tables_by_label["Table 3.5.1"].markdown

    assert tables_by_label["Table 5.3.1"].page == 25
    assert "True positive (TP)" in tables_by_label["Table 5.3.1"].markdown
    assert "False negative (FN)" in tables_by_label["Table 5.3.1"].markdown
    assert "False positive (FP)" in tables_by_label["Table 5.3.1"].markdown
    assert "True negative (TN)" in tables_by_label["Table 5.3.1"].markdown

    assert tables_by_label["Table 8.2.1"].page == 40
    assert "| Sigmoid |" in tables_by_label["Table 8.2.1"].markdown
    assert "| tanh |" in tables_by_label["Table 8.2.1"].markdown

    # Verify all 18 figures cropped cleanly to valid non-empty PNGs
    figures_by_label = {f.label: f for f in parsed.figures}
    assert figures_by_label["Figure 7.1.1"].page == 33
    assert figures_by_label["Figure 7.1.1"].section == "7.1 Decision Trees"
    assert figures_by_label["Figure 5.3.1"].page == 27
    assert figures_by_label["Figure 5.5.1"].page == 27
    assert figures_by_label["Figure 8.1.1"].page == 39
    assert figures_by_label["Figure 8.2.1"].page == 39

    for fig in parsed.figures:
        img_path = Path(fig.image_path)
        assert img_path.exists(), f"Missing cropped figure: {img_path}"
        assert img_path.stat().st_size > 5000, f"Figure too small: {img_path}"
        pix = pymupdf.Pixmap(str(img_path))
        assert pix.width > 200 and pix.height > 150

    # Verify numbered formulas (Option B labels)
    formulas_by_label = {eq.label: eq for eq in parsed.formulas}
    assert set(formulas_by_label.keys()) == {"(2.2.1)", "(2.3.1)", "(3.1.1)", "(4.1.1)"}
    assert formulas_by_label["(2.2.1)"].page == 11
    assert formulas_by_label["(2.2.1)"].section == "2.2 Probability and Uncertainty"
    assert formulas_by_label["(4.1.1)"].page == 20

    # Verify intact Worked Example on PDF p. 16 (house-price model)
    p16_examples = [
        b for b in parsed.blocks
        if b.page == 16 and b.kind == "worked_example"
    ]
    assert len(p16_examples) == 1
    assert "40" in p16_examples[0].text
    assert "2.1" in p16_examples[0].text
    assert "1.5" in p16_examples[0].text

    # Verify running headers were stripped from extracted blocks
    for b in parsed.blocks:
        assert not b.text.startswith("2 CHAPTER 1")
        assert not b.text.startswith("12 CHAPTER 3")
        assert not b.text.startswith("44 CHAPTER A")
