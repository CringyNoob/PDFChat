# System Architecture

This document illustrates how `Machine_Learning_Essentials.pdf` is transformed into a structured hybrid index and how an incoming `POST /ask` question produces a verified, cited answer.

## End-to-End Dataflow

```mermaid
flowchart TD
    subgraph Ingestion["1. Offline Ingestion & Indexing (build_index.py)"]
        PDF["Machine_Learning_Essentials.pdf (48 PDF pages)"] --> Parser["pdf_parser.py\n(Strip headers/footers, track sections, map PDF page 1..48)"]
        Parser --> Tables["table_extractor.py\n(15 booktabs + 2x2 Markdown tables)"]
        Parser --> Figures["figure_extractor.py\n(18 vector bbox 300-DPI PNG crops)"]
        Parser --> Formulas["Numbered Formulas\n((2.2.1), (2.3.1), (3.1.1), (4.1.1))"]
        Parser --> Boxes["Prose & Intact Callout Boxes\n(Definitions, Worked Examples, Key Ideas)"]
        Figures --> FigJSON["data/processed/figure_descriptions.json\n(Gemini Vision searchable text cache)"]
        Tables --> Chunker["chunker.py\n(Atomic tables/figures/formulas/examples + <=1600-char page-bounded prose)"]
        FigJSON --> Chunker
        Formulas --> Chunker
        Boxes --> Chunker
        Chunker --> ChunksJSON["data/processed/chunks.json (144 chunks)"]
        ChunksJSON --> FastEmbed["fastembed (BAAI/bge-small-en-v1.5)"]
        FastEmbed --> FAISS["data/index/chunks.faiss (IndexFlatIP)"]
    end

    subgraph Serving["2. Online Request Pipeline (POST /ask)"]
        Q["POST /ask {question}"] --> Gate["Zero-Compute Input Gate\n(Empty/whitespace/oversized -> HTTP 400; 0 tokens spent)"]
        Gate --> Ret["hybrid_retriever.py\n(FAISS top-12 + BM25 top-12 + Explicit Label Pin -> RRF top-6)"]
        FAISS --> Ret
        ChunksJSON --> Ret
        Ret --> QA["engine.py (Gemini 3.5 Flash-Lite, temp=0.0)"]
        QA <--> Math["python_math.py\n(AST-sandboxed calculator tool, no eval/exec)"]
        QA --> Enforcer["Deterministic Citation & Abstention Enforcer\n(verdict=unanswerable -> sources=[]; else map CHUNK_i -> SourceItem)"]
        Enforcer --> Resp["JSON {answer, sources[]} + Telemetry Headers"]
    end
```

## How PDF Pages Become Chunks
1. **Page & Section Tracking**: `pdf_parser.py` walks PDF pages `1..48` (`page_idx + 1`), strips running headers (`y < 44`) and bottom book folios (`y > 676`) so printed book page numbers (`1..44`) never pollute text or citations, and tracks section headers (`1.1`..`A.4`).
2. **Tables & Figures Extracted First**: `table_extractor.py` reconstructs all 15 tables into Markdown and `figure_extractor.py` crops all 18 vector figures into PNGs. Their bounding boxes act as exclusion zones so plot axis ticks and table cells do not duplicate into prose.
3. **Atomic Chunk Assembly**: `chunker.py` builds 144 chunks—1 chunk per table (15), 1 per figure + description (18), 1 per numbered formula + context (4), 1 per `Worked Example` box, and page/section-bounded prose chunks (`<= 1,600` chars) prefixed with `[Section | PDF Page | Type | Label]`.

## How a Question Becomes an Answer
1. **Zero-Compute Gate**: `validate_question()` rejects empty, whitespace-only, or `> 2000`-char strings immediately with HTTP `400` before touching embeddings, FAISS, or Gemini.
2. **Hybrid Retrieval**: `HybridRetriever.retrieve()` merges `FAISS` semantic similarity, `BM25Okapi` keyword matching, and regex pinning for explicit `Table`/`Figure`/`(X.Y.Z)` references using Reciprocal Rank Fusion (`k=60`).
3. **Tool-Assisted Grounded Reasoning**: Gemini 3.5 Flash-Lite receives the top-6 `[CHUNK_i]` blocks, invokes `evaluate_math` (AST-whitelisted Python arithmetic) for any calculation, and returns `{"verdict", "answer", "used_chunk_ids"}`.
4. **Citation Enforcer**: Python maps `used_chunk_ids` back to exact `SourceItem(section, page, type, label)` records from `chunks.json`—eliminating fabricated page numbers or labels—and forces `sources = []` on `unanswerable` verdicts.
