"""Strict Pydantic data contracts for API requests, responses, and PDF ingestion."""

from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["text", "table", "figure", "formula"]
BlockKind = Literal[
    "prose",
    "definition",
    "worked_example",
    "key_idea",
    "summary",
    "exercise",
]


def validate_question(raw_question: str, max_length: int = 2000) -> str:
    """Trim whitespace and reject empty or oversized questions before any compute."""
    if not isinstance(raw_question, str):
        raise ValueError("Question must be a string.")
    cleaned = raw_question.strip()
    if not cleaned:
        raise ValueError("Question must not be empty or whitespace-only.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Question exceeds maximum length of {max_length} characters."
        )
    return cleaned


class SourceItem(BaseModel):
    """Exact source citation matching the NidusLab POST /ask contract."""

    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    label: str = ""


class ChatTurn(BaseModel):
    """Single prior conversation turn for optional multi-turn follow-up context."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)
    sources: list[SourceItem] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Incoming POST /ask request payload (stateless or optional multi-turn history)."""

    question: str
    history: list[ChatTurn] = Field(default_factory=list)


class AskResponse(BaseModel):
    """Outgoing POST /ask response payload."""

    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


class ExtractedTable(BaseModel):
    """Structured Markdown table extracted from a single PDF page."""

    label: str = Field(..., min_length=1)
    caption: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    markdown: str = Field(..., min_length=1)
    bbox: tuple[float, float, float, float]


class ExtractedFigure(BaseModel):
    """Cropped vector figure metadata and optional transcription."""

    label: str = Field(..., min_length=1)
    caption: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    image_path: str = Field(..., min_length=1)
    bbox: tuple[float, float, float, float]
    description: str = ""


class ExtractedFormula(BaseModel):
    """Numbered or display formula paired with its governing explanation."""

    label: str = ""
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    formula_text: str = Field(..., min_length=1)
    context_text: str = ""
    bbox: tuple[float, float, float, float]


class ExtractedBlock(BaseModel):
    """Prose paragraph or intact shaded callout box extracted from a PDF page."""

    kind: BlockKind
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    text: str = Field(..., min_length=1)
    bbox: tuple[float, float, float, float]


class ParsedDocument(BaseModel):
    """Complete structured output of parsing Machine_Learning_Essentials.pdf."""

    total_pages: int = Field(..., ge=1)
    tables: list[ExtractedTable] = Field(default_factory=list)
    figures: list[ExtractedFigure] = Field(default_factory=list)
    formulas: list[ExtractedFormula] = Field(default_factory=list)
    blocks: list[ExtractedBlock] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Atomic or page-bounded chunk stored in the hybrid retrieval index."""

    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    raw_content: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    label: str = ""
