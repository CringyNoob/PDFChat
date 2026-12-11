"""Unit tests for configuration and strict Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentChunk,
    SourceItem,
    validate_question,
)


def test_source_item_validates_bounds_and_types() -> None:
    item_fig = SourceItem(
        section="7.1 Decision Trees",
        page=33,
        type="figure",
        label="Figure 7.1.1",
    )
    assert item_fig.page == 33
    assert item_fig.label == "Figure 7.1.1"

    item_formula = SourceItem(
        section="2.2 Probability and Uncertainty",
        page=11,
        type="formula",
        label="(2.2.1)",
    )
    assert item_formula.type == "formula"
    assert item_formula.label == "(2.2.1)"

    item_text = SourceItem(
        section="3.2 Fitting by Least Squares",
        page=16,
        type="text",
    )
    assert item_text.label == ""

    with pytest.raises(ValidationError):
        SourceItem(section="Cover", page=0, type="text")

    with pytest.raises(ValidationError):
        SourceItem(section="End", page=49, type="text")

    with pytest.raises(ValidationError):
        SourceItem(section="1.1", page=5, type="image")  # type: ignore[arg-type]


def test_ask_request_and_response_serialization() -> None:
    req = AskRequest(question="  Which algorithms are slow to scale? ")
    assert "slow" in req.question

    resp = AskResponse(
        answer="k-NN and kernel SVM.",
        sources=[
            SourceItem(
                section="A.1 Algorithm Selection Guide",
                page=47,
                type="table",
                label="Table A.1.1",
            )
        ],
    )
    dumped = resp.model_dump()
    assert dumped == {
        "answer": "k-NN and kernel SVM.",
        "sources": [
            {
                "section": "A.1 Algorithm Selection Guide",
                "page": 47,
                "type": "table",
                "label": "Table A.1.1",
            }
        ],
    }

    empty_resp = AskResponse(answer="I don't know.", sources=[])
    assert empty_resp.sources == []


def test_validate_question_rejects_empty_and_oversized() -> None:
    assert validate_question("  What is overfitting? \n") == "What is overfitting?"

    for bad in ("", "   ", "\n\t  "):
        with pytest.raises(ValueError, match="empty"):
            validate_question(bad)

    with pytest.raises(ValueError, match="maximum length"):
        validate_question("a" * 2001, max_length=2000)


def test_document_chunk_and_settings_paths() -> None:
    chunk = DocumentChunk(
        chunk_id="table_A_1_1",
        text="[Section: A.1 Algorithm Selection Guide | PDF Page: 47 | Type: table | Label: Table A.1.1]\n...",
        raw_content="| Algorithm | ...",
        section="A.1 Algorithm Selection Guide",
        page=47,
        type="table",
        label="Table A.1.1",
    )
    assert chunk.page == 47

    settings = Settings()
    assert settings.pdf_full_path.name == "Machine_Learning_Essentials.pdf"
    assert settings.figure_descriptions_path.name == "figure_descriptions.json"
