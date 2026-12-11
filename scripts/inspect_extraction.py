"""CLI audit script to inspect extracted tables, figures, formulas, and blocks."""

from pathlib import Path

from app.config import get_settings
from app.ingestion.pdf_parser import parse_pdf


def main() -> None:
    settings = get_settings()
    parsed = parse_pdf(
        pdf_path=settings.pdf_full_path,
        figures_dir=settings.figures_dir,
        figure_descriptions_path=settings.figure_descriptions_path,
    )
    print(f"Total PDF pages: {parsed.total_pages}")
    print(f"Extracted tables: {len(parsed.tables)}")
    print(f"Extracted figures: {len(parsed.figures)}")
    print(f"Extracted formulas: {len(parsed.formulas)}")
    print(f"Extracted text/callout blocks: {len(parsed.blocks)}")

    target_tables = {"Table 1.3.1", "Table 3.5.1", "Table 5.3.1", "Table 6.2.1", "Table A.1.1"}
    print("\n=== KEY TABLES ===")
    for t in parsed.tables:
        if t.label in target_tables:
            print(f"\n[{t.label} | section={t.section} | page={t.page}]")
            print(t.markdown)

    print("\n=== ALL 15 TABLES SUMMARY ===")
    for t in parsed.tables:
        row_count = len([ln for ln in t.markdown.splitlines() if ln.startswith("|")]) - 2
        print(f"  {t.label:12s} | p.{t.page:2d} | {t.section:40s} | rows={row_count}")

    print("\n=== ALL 18 FIGURES SUMMARY ===")
    for f in parsed.figures:
        size_kb = Path(f.image_path).stat().st_size / 1024.0
        print(
            f"  {f.label:13s} | p.{f.page:2d} | {f.section:40s} | "
            f"{size_kb:6.1f} KB | {Path(f.image_path).name}"
        )

    print("\n=== ALL 4 NUMBERED FORMULAS ===")
    for eq in parsed.formulas:
        print(f"  {eq.label:8s} | p.{eq.page:2d} | {eq.section:35s} | {eq.formula_text}")

    print("\n=== SAMPLE BLOCKS (PDF p.16 & p.33) ===")
    for b in parsed.blocks:
        if b.page in (16, 33):
            preview = b.text.replace("\n", " // ")[:140]
            print(f"  p.{b.page} [{b.kind:14s}] ({b.section}): {preview}")


if __name__ == "__main__":
    main()
