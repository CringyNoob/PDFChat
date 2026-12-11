"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime configuration for ingestion, retrieval, and FastAPI QA."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    pdf_path: str = "Machine_Learning_Essentials.pdf"
    data_dir: str = "data"
    retrieval_top_k: int = 6
    max_question_length: int = 2000
    llm_timeout_seconds: int = 30
    llm_max_retries: int = 2

    @property
    def pdf_full_path(self) -> Path:
        """Return absolute path to the reference textbook PDF."""
        path = Path(self.pdf_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def data_full_path(self) -> Path:
        """Return absolute path to the root data directory."""
        path = Path(self.data_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def figures_dir(self) -> Path:
        """Return directory containing 300-DPI cropped figure PNGs."""
        return self.data_full_path / "figures"

    @property
    def processed_dir(self) -> Path:
        """Return directory containing serialized chunks and figure descriptions."""
        return self.data_full_path / "processed"

    @property
    def index_dir(self) -> Path:
        """Return directory containing persisted FAISS vector index files."""
        return self.data_full_path / "index"

    @property
    def figure_descriptions_path(self) -> Path:
        """Return path to committed JSON file of figure descriptions."""
        return self.processed_dir / "figure_descriptions.json"

    @property
    def chunks_path(self) -> Path:
        """Return path to serialized atomic document chunks JSON."""
        return self.processed_dir / "chunks.json"

    @property
    def faiss_index_path(self) -> Path:
        """Return path to persisted FAISS IndexFlatIP file."""
        return self.index_dir / "chunks.faiss"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
