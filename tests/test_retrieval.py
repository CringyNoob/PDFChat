"""Retrieval recall tests over the built FAISS + BM25 hybrid index."""

import pytest

from app.config import get_settings
from app.retrieval.hybrid_retriever import HybridRetriever


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    settings = get_settings()
    return HybridRetriever.from_disk(
        chunks_path=settings.chunks_path,
        faiss_index_path=settings.faiss_index_path,
        embedding_model=settings.embedding_model,
    )


@pytest.mark.parametrize(
    ("query", "expected_page", "expected_type", "expected_label"),
    [
        ("Which algorithms are slow to scale to big data?", 47, "table", "Table A.1.1"),
        ("Loan tree: income above 40k, debt ratio 0.5. Approve?", 33, "figure", "Figure 7.1.1"),
        ("House-price model: 70 m2, 5 years old. Price?", 16, "text", ""),
        ("Does ridge regression set weights to exactly zero?", 18, "table", "Table 3.5.1"),
        ("What is the fitted line equation in Figure 3.2.1?", 16, "figure", "Figure 3.2.1"),
        ("Which classifier has higher AUC in Figure 5.3.1?", 27, "figure", "Figure 5.3.1"),
        ("How many parameters does the neural network in Figure 8.1.1 have?", 39, "figure", "Figure 8.1.1"),
        ("What is Bayes' theorem formula (2.2.1)?", 11, "formula", "(2.2.1)"),
        ("What is the sigmoid function formula?", 20, "formula", "(4.1.1)"),
        ("What are TP, FN, FP, and TN in the confusion matrix?", 25, "table", "Table 5.3.1"),
    ],
)
def test_hybrid_retriever_hits_ground_truth_in_top_k(
    retriever: HybridRetriever,
    query: str,
    expected_page: int,
    expected_type: str,
    expected_label: str,
) -> None:
    hits = retriever.retrieve(query, top_k=5)
    assert len(hits) > 0
    matched = any(
        h.chunk.page == expected_page
        and h.chunk.type == expected_type
        and h.chunk.label == expected_label
        for h in hits
    )
    assert matched, (
        f"Expected ({expected_page}, {expected_type}, {expected_label!r}) for {query!r}; "
        f"got {[(h.chunk.page, h.chunk.type, h.chunk.label) for h in hits]}"
    )


def test_typo_and_incomplete_query_normalization(retriever: HybridRetriever) -> None:
    # Severe typos + ML abbreviation should still retrieve Definition 5.1.2 (PDF p. 24)
    norm = retriever.normalize_query("wat is data lekege in ml")
    assert "leakage" in norm
    assert "machine learning" in norm
    hits = retriever.retrieve("wat is data lekege in ml", top_k=4)
    assert any(h.chunk.page == 24 for h in hits)

    # Laplace smoothing typo should retrieve PDF p. 31
    hits_lap = retriever.retrieve("explan laplas smothing in naiv bayz", top_k=4)
    assert any(h.chunk.page == 31 for h in hits_lap)

    # Out-of-book terms must NOT falsely snap to unrelated textbook words
    norm_oob = retriever.normalize_query("how dose lora finetun rlhf llm")
    assert "lora" in norm_oob
    assert "rlhf" in norm_oob


def test_followup_carry_forward_pinning_and_context_hint(retriever: HybridRetriever) -> None:
    from app.schemas import SourceItem

    # 1. Style follow-up with carry-forward pinned source keeps Turn 1's overfitting chunk
    prev_overfit = [
        SourceItem(
            section="3.3 Flexibility, Underfitting and Overfitting",
            page=16,
            type="text",
            label="",
        )
    ]
    hits_simple = retriever.retrieve(
        "Explain it in a simpler way as if a high schooler would understand",
        top_k=5,
        pinned_sources=prev_overfit,
        context_hint="What is overfitting?",
    )
    assert any(
        h.chunk.page == 16 and "Overfitting" in h.chunk.raw_content
        for h in hits_simple
    )

    # 2. Real-life example follow-up on Bayes' theorem pulls p. 11 medical test example
    hits_bayes_ex = retriever.retrieve(
        "Use a real-life example to explain it",
        top_k=5,
        pinned_sources=[
            SourceItem(
                section="2.2 Probability and Uncertainty",
                page=11,
                type="formula",
                label="(2.2.1)",
            )
        ],
        context_hint="What is Bayes' theorem?",
    )
    assert any(
        h.chunk.page == 11 and "medical test" in h.chunk.raw_content.lower()
        for h in hits_bayes_ex
    )

    # 3. Follow-up calculation retains p. 16 house-price worked example
    hits_house = retriever.retrieve(
        "What if it is 120 m2 instead?",
        top_k=5,
        pinned_sources=[
            SourceItem(
                section="3.2 Fitting by Least Squares",
                page=16,
                type="text",
                label="",
            )
        ],
        context_hint="House-price model: 70 m2, 5 years old. Price?",
    )
    assert any(
        h.chunk.page == 16 and "intercept of 40" in h.chunk.raw_content
        for h in hits_house
    )
