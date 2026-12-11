"""Hybrid retriever combining FAISS dense vectors, BM25 lexical scoring, and RRF."""

import difflib
import json
import os
import re
from pathlib import Path

# Prevent hf_xet hangs on Windows during initial fastembed model download
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import faiss
import numpy as np
from fastembed import TextEmbedding
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from app.schemas import DocumentChunk, SourceItem

EXPLICIT_TABLE_FIG_RE = re.compile(
    r"\b(Table|Figure)\s+((?:[1-9]|A)\.\d+\.\d+)\b",
    re.IGNORECASE,
)
EXPLICIT_EQ_RE = re.compile(r"\(((?:[1-9]|A)\.\d+\.\d+)\)")
EXPLICIT_SECTION_RE = re.compile(r"\b(?:Section\s+)?((?:[1-9]|A)\.\d+)\b", re.IGNORECASE)
EXPLICIT_PAGE_RE = re.compile(r"\bpage\s+(\d{1,2})\b", re.IGNORECASE)
EXPLICIT_DEF_RE = re.compile(r"\bDefinition\s+((?:[1-9]|A)\.\d+\.\d+)\b", re.IGNORECASE)
FOLLOWUP_CUE_RE = re.compile(
    r"\b(it|that|this|them|those|instead|simpler|simple|easier|eli5|high school|highschool|"
    r"example|examples|real[- ]life|summarize|summary|shorter|brief|rephrase|reword|"
    r"explain|more|detail|details|why|what if|same|above|previous|again)\b",
    re.IGNORECASE,
)
EXAMPLE_CUE_RE = re.compile(r"\b(example|examples|real[- ]life|worked example)\b", re.IGNORECASE)

ML_ABBREVIATIONS: dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "nn": "neural network",
    "cv": "cross-validation",
    "knn": "k-nn",
}

FUZZY_STOPWORDS: set[str] = {
    "what", "when", "where", "which", "does", "dont", "cant", "wont",
    "with", "from", "this", "that", "have", "about", "explain",
    "difference", "between", "calculate", "compute", "predict",
    "approve", "reject", "true", "false", "fine", "tune", "finetune",
}


class RetrievedChunk(BaseModel):
    """Retrieved document chunk with dense, sparse, and fused RRF scores."""

    chunk: DocumentChunk
    rrf_score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving hyphenated terms, decimals, and split sub-tokens."""
    lowered = text.lower().replace("−", "-").replace("–", "-")
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok:
            tokens.append(tok.replace("-", ""))
            tokens.extend(part for part in tok.split("-") if part)
    return tokens


class Embedder:
    """Thin wrapper over fastembed returning L2-normalized float32 embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH") or None
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of documents/queries into L2-normalized float32 vectors."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into shape (1, dim)."""
        return self.embed_texts([query])


def load_chunks_from_json(chunks_path: Path) -> list[DocumentChunk]:
    """Load serialized DocumentChunk list from JSON."""
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    return [DocumentChunk.model_validate(item) for item in raw]


def save_chunks_to_json(chunks: list[DocumentChunk], chunks_path: Path) -> None:
    """Persist DocumentChunk list to JSON."""
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump() for chunk in chunks]
    chunks_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


class HybridRetriever:
    """In-memory FAISS + BM25 hybrid retriever with explicit reference pinning and RRF."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        faiss_index: faiss.Index,
        embedder: Embedder,
    ) -> None:
        if len(chunks) != faiss_index.ntotal:
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match FAISS index size ({faiss_index.ntotal})."
            )
        self.chunks = chunks
        self.chunks_by_id: dict[str, DocumentChunk] = {
            c.chunk_id: c for c in chunks
        }
        self.faiss_index = faiss_index
        self.embedder = embedder

        tokenized_corpus = [tokenize_for_bm25(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._corpus_vocab = sorted(
            {
                tok
                for c in chunks
                for tok in tokenize_for_bm25(c.raw_content)
                if tok.isalpha() and len(tok) >= 4
            }
        )
        self._corpus_vocab_set = set(self._corpus_vocab)

    def normalize_query(self, question: str) -> str:
        """Expand ML shorthand and fuzzy-correct typos against the textbook vocabulary."""
        tokens = re.findall(
            r"[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)*|[^\sA-Za-z0-9]+", question
        )
        normalized: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if low in ML_ABBREVIATIONS:
                normalized.append(ML_ABBREVIATIONS[low])
            elif (
                low.isalpha()
                and len(low) >= 4
                and low not in self._corpus_vocab_set
                and low not in FUZZY_STOPWORDS
            ):
                cutoff = 0.80 if len(low) == 4 else 0.75
                matches = difflib.get_close_matches(
                    low, self._corpus_vocab, n=1, cutoff=cutoff
                )
                normalized.append(matches[0] if matches else tok)
            else:
                normalized.append(tok)
        return " ".join(normalized)

    @classmethod
    def from_disk(
        cls,
        chunks_path: Path,
        faiss_index_path: Path,
        embedding_model: str,
    ) -> "HybridRetriever":
        """Load persisted chunks JSON and FAISS index from disk."""
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        if not faiss_index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")

        chunks = load_chunks_from_json(chunks_path)
        index = faiss.read_index(str(faiss_index_path))
        embedder = Embedder(model_name=embedding_model)
        return cls(chunks=chunks, faiss_index=index, embedder=embedder)

    def _find_pinned_indices(self, question: str) -> set[int]:
        """Detect explicit Table/Figure/Equation/Definition/Section/Page mentions."""
        pinned: set[int] = set()

        explicit_labels = {
            f"{m.group(1).capitalize()} {m.group(2)}"
            for m in EXPLICIT_TABLE_FIG_RE.finditer(question)
        }
        explicit_eqs = {f"({m.group(1)})" for m in EXPLICIT_EQ_RE.finditer(question)}
        explicit_defs = {f"Definition {m.group(1)}" for m in EXPLICIT_DEF_RE.finditer(question)}
        explicit_secs = {m.group(1) for m in EXPLICIT_SECTION_RE.finditer(question)}
        explicit_pages = {
            int(m.group(1))
            for m in EXPLICIT_PAGE_RE.finditer(question)
            if 1 <= int(m.group(1)) <= 48
        }

        for idx, chunk in enumerate(self.chunks):
            if chunk.label and (chunk.label in explicit_labels or chunk.label in explicit_eqs):
                pinned.add(idx)
            elif any(d in chunk.raw_content for d in explicit_defs):
                pinned.add(idx)
            elif explicit_secs and any(chunk.section.startswith(sec + " ") for sec in explicit_secs):
                pinned.add(idx)
            elif chunk.page in explicit_pages:
                pinned.add(idx)

        return pinned

    def _match_pinned_source_indices(
        self,
        pinned_sources: list[SourceItem] | None,
        max_pinned: int = 2,
        include_section_example: bool = False,
    ) -> set[int]:
        """Map previous assistant SourceItem citations back to chunk indices."""
        if not pinned_sources:
            return set()
        matched: set[int] = set()
        pinned_sections: list[str] = []
        for src in pinned_sources[:max_pinned]:
            pinned_sections.append(src.section)
            for idx, chunk in enumerate(self.chunks):
                if (
                    chunk.page == src.page
                    and chunk.type == src.type
                    and chunk.label == src.label
                    and chunk.section == src.section
                ):
                    matched.add(idx)
                    break

        if include_section_example:
            for idx, chunk in enumerate(self.chunks):
                if chunk.chunk_id.startswith("example_") and chunk.section in pinned_sections:
                    matched.add(idx)
                    break
        return matched

    def retrieve(
        self,
        question: str,
        top_k: int = 6,
        candidate_pool: int = 12,
        rrf_k: int = 60,
        pinned_sources: list[SourceItem] | None = None,
        context_hint: str = "",
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using FAISS dense + BM25 sparse + Reciprocal Rank Fusion."""
        n_chunks = len(self.chunks)
        if n_chunks == 0:
            return []

        normalized_q = self.normalize_query(question)
        search_query = normalized_q
        if context_hint.strip():
            word_count = len(question.split())
            if word_count <= 14 or FOLLOWUP_CUE_RE.search(question):
                normalized_hint = self.normalize_query(context_hint.strip())
                search_query = f"{normalized_q} {normalized_hint}"

        pool = min(candidate_pool, n_chunks)

        # 1. Dense FAISS cosine search
        query_vec = self.embedder.embed_query(search_query)
        dense_scores_arr, dense_indices_arr = self.faiss_index.search(query_vec, pool)
        dense_ranks: dict[int, int] = {}
        dense_scores: dict[int, float] = {}
        for rank, (idx, score) in enumerate(
            zip(dense_indices_arr[0].tolist(), dense_scores_arr[0].tolist()),
            start=1,
        ):
            if idx >= 0:
                dense_ranks[idx] = rank
                dense_scores[idx] = float(score)

        # 2. Sparse BM25 lexical search
        q_tokens = tokenize_for_bm25(search_query)
        bm25_all = self._bm25.get_scores(q_tokens) if q_tokens else np.zeros(n_chunks)
        bm25_order = np.argsort(-bm25_all)[:pool]
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_order.tolist(), start=1):
            score_val = float(bm25_all[idx])
            if score_val > 0.0:
                bm25_ranks[idx] = rank
                bm25_scores[idx] = score_val

        # 3. Explicit reference pinning + carry-forward source pinning for follow-ups
        pinned = self._find_pinned_indices(search_query)
        wants_example = bool(EXAMPLE_CUE_RE.search(question))
        carry_pinned = self._match_pinned_source_indices(
            pinned_sources,
            max_pinned=2,
            include_section_example=wants_example,
        )

        # 4. Reciprocal Rank Fusion (RRF)
        candidate_indices = (
            set(dense_ranks.keys()) | set(bm25_ranks.keys()) | pinned | carry_pinned
        )
        scored: list[RetrievedChunk] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in dense_ranks:
                rrf += 1.0 / (rrf_k + dense_ranks[idx])
            if idx in bm25_ranks:
                rrf += 1.0 / (rrf_k + bm25_ranks[idx])
            if idx in pinned:
                rrf += 0.05
            if idx in carry_pinned:
                rrf += 0.035
            scored.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rrf_score=rrf,
                    dense_score=dense_scores.get(idx, 0.0),
                    bm25_score=bm25_scores.get(idx, 0.0),
                )
            )

        scored.sort(key=lambda item: (-item.rrf_score, -item.dense_score, -item.bm25_score))
        return scored[:top_k]
