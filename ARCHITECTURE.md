# System Architecture

This document illustrates how [`Machine_Learning_Essentials.pdf`](Machine_Learning_Essentials.pdf) (48 PDF pages) is converted into a 144-chunk hybrid search index offline, and how an incoming `POST /ask` request (stateless or multi-turn follow-up) becomes a verified, strictly grounded answer.

## 1. End-to-End Dataflow Diagram

```mermaid
flowchart TD
    subgraph Ingestion["1. Offline Ingestion & Indexing (app/ingestion/build_index.py)"]
        PDF["Machine_Learning_Essentials.pdf\n(48 PDF pages; 4-page front-matter offset)"] --> Parser["pdf_parser.py\n(Strip headers y<44 & folios y>676,\ntrack sections 1.1..A.4, PDF page 1..48)"]
        Parser --> Tables["table_extractor.py\n(15 LaTeX booktabs + Table 5.3.1\n2x2 matrix -> intact Markdown)"]
        Parser --> Figures["figure_extractor.py\n(18 vector figures -> 300-DPI PNG crops\n+ bbox exclusion zones)"]
        Parser --> Formulas["Numbered Formulas\n((2.2.1), (2.3.1), (3.1.1), (4.1.1)\n+ governing prose context)"]
        Parser --> Boxes["Prose & Intact Callout Boxes\n(Definitions, Worked Examples, Key Ideas)"]
        Figures --> FigJSON["data/processed/figure_descriptions.json\n(Committed searchable descriptions;\nrefreshable via Gemini Vision)"]
        Tables --> Chunker["chunker.py\n(Atomic tables/figures/formulas/worked examples\n+ <=1,600-char page-bounded prose)"]
        FigJSON --> Chunker
        Formulas --> Chunker
        Boxes --> Chunker
        Chunker --> ChunksJSON["data/processed/chunks.json\n(144 structured chunks)"]
        ChunksJSON --> FastEmbed["Local CPU fastembed\n(BAAI/bge-small-en-v1.5, 384-dim)"]
        FastEmbed --> FAISS["data/index/chunks.faiss\n(FAISS IndexFlatIP)"]
    end

    subgraph Serving["2. Online Request Pipeline (POST /ask & POST /ask/stream)"]
        Req["POST /ask\n{question, optional history[]}"] --> Gate["Zero-Compute Input Gate (validate_question)\n(Empty / whitespace / >2000 chars -> HTTP 400;\n0 embeddings & 0 LLM tokens spent)"]
        Gate --> Norm["Query Normalizer & Follow-Up Resolver\n(ML shorthand + textbook-vocab fuzzy typo fix\n+ carry-forward source & companion example pins)"]
        Norm --> Ret["hybrid_retriever.py\n(FAISS top-12 + BM25Okapi top-12 + Regex/History Pins\n-> Reciprocal Rank Fusion top-4 / top-5)"]
        FAISS --> Ret
        ChunksJSON --> Ret
        Ret --> QA["engine.py (gemini-3.5-flash-lite,\ntemp=0.0, thinking_level=MINIMAL,\nStrict Book-Only Mode)"]
        QA <--> Math["python_math.py (evaluate_math)\n(Single-script batched AST-sandboxed Python\ncalculator; zero eval/exec)"]
        QA --> Enforcer["Deterministic Citation & Abstention Enforcer\n(verdict=unanswerable -> sources=[];\nelse map CHUNK_i -> stored SourceItem)"]
        Enforcer --> Resp["HTTP 200 JSON {answer, sources[]}\n+ X-Latency-Ms / Token / Cost Headers"]
    end
```

---

## 2. Offline Pipeline: How the PDF Becomes 144 Chunks

1. **Page-Accurate Layout Parsing ([`pdf_parser.py`](app/ingestion/pdf_parser.py))**:
   - Iterates through all 48 PDF pages using 1-based PDF page indices (`1..48`), stripping running headers (`y < 44`) and printed bottom book page numbers (`y > 676`) so the 4-page front-matter offset (`pdf_page = book_page + 4`) never corrupts citations.
   - Tracks active chapter/section headings (`1.1 What Is Machine Learning?` through `A.4 Quick Reference Formulas`) across page boundaries.
2. **Table & Vector Figure Extraction First ([`table_extractor.py`](app/ingestion/table_extractor.py), [`figure_extractor.py`](app/ingestion/figure_extractor.py))**:
   - Reconstructs all **15 tables** (14 borderless `booktabs` rule tables + `Table 5.3.1` 2×2 confusion matrix) into clean Markdown tables with rows and columns preserved.
   - Bounds and crops all **18 vector-drawn figures** at 300 DPI (`data/figures/Figure_X_Y_Z.png`) and pairs each caption with its rich visual transcription in [`data/processed/figure_descriptions.json`](data/processed/figure_descriptions.json).
   - Registers all table and figure bounding boxes as exclusion zones so floating plot axis numbers and table cells are never double-extracted as fractured prose.
3. **Structure-Preserving Chunking & Indexing ([`chunker.py`](app/ingestion/chunker.py), [`build_index.py`](app/ingestion/build_index.py))**:
   - Emits **144 chunks** into [`data/processed/chunks.json`](data/processed/chunks.json): every table (15), figure + description (18), numbered equation + context (4: `(2.2.1)`, `(2.3.1)`, `(3.1.1)`, `(4.1.1)`), and `Worked Example` callout box is stored as an indivisible chunk.
   - Remaining prose and definitions are grouped within a single `(PDF page, section)` up to `1,600` characters (~350–400 tokens) with a 1-block overlap when needed, prefixed with `[Section | PDF Page | Type | Label]`, and embedded locally via `fastembed` (`BAAI/bge-small-en-v1.5`) into [`data/index/chunks.faiss`](data/index/chunks.faiss).

---

## 3. Online Pipeline: How a Question Becomes a Verified Answer

1. **Zero-Compute Validation Gate ([`schemas.py`](app/schemas.py), [`main.py`](app/main.py))**:
   - Empty, whitespace-only, or oversized (`> 2,000` chars) questions are rejected synchronously with `HTTP 400 Bad Request` before any embedding, vector lookup, or Gemini call executes. Missing index artifacts or missing `GEMINI_API_KEY` return `HTTP 503`, and upstream LLM errors after bounded retries (`0.6s / 1.2s`) return `HTTP 502`.
2. **Typo-Tolerant Normalization & Hybrid RRF Retrieval ([`hybrid_retriever.py`](app/retrieval/hybrid_retriever.py))**:
   - `normalize_query()` expands ML shorthand (`ml`, `dl`, `nn`, `cv`, `knn`) and fuzzy-corrects misspellings against the textbook's alphabetic lexicon (`difflib`, guarded by stopwords so out-of-book acronyms never false-match) in `< 1 ms`.
   - When optional multi-turn `history` is supplied, short/pronoun follow-ups inherit a lightweight topic hint from the prior user question and pin the prior assistant turn's cited chunks (plus any same-section `Worked Example` chunk when the user asks for a real-life example).
   - Dense `FAISS` top-12, lexical `BM25Okapi` top-12, explicit label/equation/section pins, and follow-up carry-forward pins are merged via Reciprocal Rank Fusion (`k=60`), selecting `top_k=4` chunks (`top_k=5` for follow-ups) in ~14 ms locally.
3. **Minimal-Latency Grounded QA & Batched AST Math ([`engine.py`](app/qa/engine.py), [`python_math.py`](app/qa/python_math.py), [`prompts.py`](app/qa/prompts.py))**:
   - `gemini-3.5-flash-lite` runs at `temperature=0.0` with `thinking_level="MINIMAL"` under **Strict Book-Only Mode** (no outside facts, no invented analogies/metaphors, book-only examples, false-premise refutation).
   - Any numerical calculation invokes `evaluate_math` in a single batched multi-line Python script parsed through a strict `ast` node whitelist (zero `eval`/`exec`).
4. **Deterministic Citation & Abstention Enforcer ([`engine.py`](app/qa/engine.py))**:
   - Python maps the model's `used_chunk_ids` (`["CHUNK_1", ...]`) directly to stored `SourceItem(section, page, type, label)` metadata and forces `"sources": []` whenever `verdict == "unanswerable"`, returning the exact `{"answer", "sources"}` JSON contract.
