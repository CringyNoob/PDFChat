# NidusLab PDF Chatbot — *Machine Learning Essentials*

A grounded Python + FastAPI question-answering system for [Machine_Learning_Essentials.pdf](Machine_Learning_Essentials.pdf) (48 pages) that reads prose, 15 `booktabs` tables, 18 vector-drawn figures, and mathematical formulas/worked examples—citing exact 1-based PDF pages (`1..48`), sections, and labels, computing arithmetic deterministically in Python, and abstaining cleanly on out-of-book questions.

## Models & Stack
- **QA & Vision Transcription LLM**: `gemini-3.5-flash-lite` via the official `google-genai` SDK (`GEMINI_API_KEY`).
- **Embeddings**: Local CPU `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) — zero external API quota used for indexing or query embeddings.
- **Zero-Vision Runtime**: All 18 vector figures were cropped at 300 DPI (`data/figures/`) and transcribed into [data/processed/figure_descriptions.json](data/processed/figure_descriptions.json), so the API runs without needing a vision call at query time.

## Quickstart

### 1. Setup Environment (Python 3.12 recommended)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Key
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

### 3. Build or Inspect the Index (Optional — pre-built artifacts included)
```bash
# Inspect extracted tables, figures, formulas, and blocks:
python -m scripts.inspect_extraction

# Rebuild chunks + FAISS index from the committed figure descriptions:
python -m app.ingestion.build_index

# Or re-run Gemini Vision transcription over all 18 cropped figures too:
python -m app.ingestion.build_index --refresh-figures
```

### 4. Start the FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 5. Call `POST /ask`
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```
Example response:
```json
{
  "answer": "No, reject the loan...",
  "sources": [
    {
      "section": "7.1 Decision Trees",
      "page": 33,
      "type": "figure",
      "label": "Figure 7.1.1"
    }
  ]
}
```

## Key Architectural Choices

1. **Tables (15 LaTeX `booktabs` + 2×2 Confusion Matrix)**:
   - Default line-grid PDF table extractors fail because the textbook's tables have no vertical borders and use `booktabs` horizontal rules (`\toprule`, `\midrule`, `\bottomrule`).
   - [table_extractor.py](app/ingestion/table_extractor.py) anchors each table at its `Table X.Y.Z.` caption, locates its horizontal rules, projects word `x0`/`x1` intervals to recover column gutters (including blank top-left column headers in Tables `3.5.1`, `4.4.1`, `6.2.1`, `7.2.1` and a dedicated handler for `Table 5.3.1`'s rotated `Actual` confusion matrix), merges multi-line wrapped rows, and renders each table as an indivisible Markdown table.

2. **Figures (18 Vector-Drawn Diagrams & Plots)**:
   - All 18 figures are drawn directly as vector paths and floating labels (`page.get_images()` returns 0 images), and several facts (e.g., `Figure 3.2.1`'s `ŷ = 1.91x + 3.43`, `Figure 5.3.1`'s `AUC=0.86` vs `0.95`, `Figure 7.1.1`'s loan tree) exist *only* inside figures.
   - [figure_extractor.py](app/ingestion/figure_extractor.py) bounds each figure between the preceding prose/callout block and its `Figure X.Y.Z.` caption, crops it at 300 DPI (`data/figures/`), excludes its floating axis labels from prose blocks, and stores rich searchable descriptions in `figure_descriptions.json`.

3. **Chunking (Structure-Preserving, ~400-token prose cap)**:
   - [chunker.py](app/ingestion/chunker.py) keeps every table (15), figure (18), numbered formula (4), and `Worked Example` box completely atomic—never splitting a table, equation, or calculation example in half.
   - Remaining prose and definitions are grouped strictly within the same `(PDF page, section)` up to `1,600` characters (~400 tokens, matching the textbook's compact subsection granularity) with 1-block overlap when a page exceeds 1,600 chars. Every chunk is mapped to its 1-based PDF page (`1..48`), accounting for the 4-page front-matter offset from printed book pages.

4. **Retrieval & Grounded QA + Math**:
   - [hybrid_retriever.py](app/retrieval/hybrid_retriever.py) fuses `FAISS` (`IndexFlatIP`) dense cosine search with `BM25Okapi` lexical search and regex explicit-label pinning (`Table X.Y.Z`, `Figure X.Y.Z`, `(X.Y.Z)`) via Reciprocal Rank Fusion (`k=60`).
   - [python_math.py](app/qa/python_math.py) provides an AST-sandboxed Python evaluator (never `eval`/`exec`) that Gemini calls for all numeric calculations.
   - [engine.py](app/qa/engine.py) maps LLM-selected `CHUNK_i` IDs deterministically in Python to `SourceItem` objects so page numbers, sections, and labels are never hallucinated, and forces `"sources": []` whenever `verdict == "unanswerable"`.
   - [main.py](app/main.py) enforces a zero-compute HTTP `400` gate rejecting empty or whitespace-only questions before embeddings, retrieval, or Gemini run.

## Bonus Features (Phase 8)
- **Web UI (`http://localhost:8000/`)**: Split-pane chat interface with client-side empty-input blocking (zero API calls on empty input), local browser chat history, Server-Sent Events streaming (`POST /ask/stream`), clickable citations that render the exact cropped 300-DPI figure PNG (`/figures/{filename}`) or reconstructed Markdown table (`/api/preview/...`) next to each answer, and per-query latency/token/cost telemetry (also attached via `X-Latency-Ms`, `X-Prompt-Tokens`, `X-Completion-Tokens`, and `X-Estimated-Cost-USD` headers on `POST /ask` without altering the strict `{"answer", "sources"}` JSON body).
- **Docker Support**:
  ```bash
  # Using Docker Compose (recommended — reads .env automatically):
  docker compose up --build -d

  # Or directly with docker build / docker run:
  docker build -t niduslab-pdf-chatbot .
  docker run --rm -p 8000:8000 --env-file .env niduslab-pdf-chatbot
  ```

## Running Tests & Benchmark
```bash
pytest -v
python -m scripts.evaluate --mode retrieval
python -m scripts.evaluate --mode live --delay 4.5
```

## What Does Not Work Well Yet (Honest Limitations)
- **Cross-Page Definitions**: A small number of definitions (e.g., `Definition 7.2.1` starting at the bottom of PDF p. 34 and continuing onto p. 35) span a page break; because chunks are page-bounded for exact `page` attribution, the tail sentence appears in the next page's prose chunk.
- **Layout-Specific Extraction Heuristics**: The `booktabs` rule detector and font-size thresholds are tuned for *Machine Learning Essentials* and would need recalibration for differently typeset textbooks.
- **Free-Tier LLM Rate Limits**: Burst traffic against a free-tier `GEMINI_API_KEY` can hit RPM caps (`429`), mitigated by bounded retries and sequential evaluation pacing.
