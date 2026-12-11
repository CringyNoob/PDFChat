"""CLI script to parse the PDF, build atomic chunks, and persist the FAISS index."""

import argparse

import faiss

from app.config import get_settings
from app.ingestion.chunker import build_chunks
from app.ingestion.figure_extractor import transcribe_figures_with_gemini
from app.ingestion.pdf_parser import parse_pdf
from app.retrieval.hybrid_retriever import Embedder, save_chunks_to_json


def build_and_persist_index(refresh_figures: bool = False) -> int:
    """Run full ingestion -> chunking -> fastembed -> FAISS index persistence."""
    settings = get_settings()

    if refresh_figures:
        parsed_raw = parse_pdf(
            pdf_path=settings.pdf_full_path,
            figures_dir=settings.figures_dir,
            figure_descriptions_path=None,
        )
        transcribe_figures_with_gemini(
            figures=parsed_raw.figures,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            output_path=settings.figure_descriptions_path,
        )

    parsed = parse_pdf(
        pdf_path=settings.pdf_full_path,
        figures_dir=settings.figures_dir,
        figure_descriptions_path=settings.figure_descriptions_path,
    )
    chunks = build_chunks(parsed)
    save_chunks_to_json(chunks, settings.chunks_path)

    embedder = Embedder(model_name=settings.embedding_model)
    vectors = embedder.embed_texts([c.text for c in chunks])
    dim = int(vectors.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(settings.faiss_index_path))

    print(
        f"Indexed {len(chunks)} chunks (dim={dim}) -> "
        f"{settings.chunks_path} & {settings.faiss_index_path}"
    )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build chunk store and FAISS index for Machine_Learning_Essentials.pdf"
    )
    parser.add_argument(
        "--refresh-figures",
        action="store_true",
        help="Re-run Gemini Vision transcription over cropped figures before indexing.",
    )
    args = parser.parse_args()
    build_and_persist_index(refresh_figures=args.refresh_figures)


if __name__ == "__main__":
    main()
