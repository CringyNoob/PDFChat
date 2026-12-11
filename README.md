# NidusLab PDF Chatbot — *Machine Learning Essentials*

A strictly grounded Python + FastAPI question-answering system built for [`Machine_Learning_Essentials.pdf`](Machine_Learning_Essentials.pdf) (48 PDF pages, 9 chapters + appendix). It extracts and indexes prose definitions, **15 LaTeX `booktabs` / confusion-matrix tables**, **18 vector-drawn figures**, and **mathematical formulas & worked examples**—citing exact 1-based PDF pages (`1..48`), sections, and labels, executing all arithmetic deterministically in an AST-sandboxed Python calculator, supporting typo-tolerant queries and strictly book-grounded follow-ups, and abstaining cleanly (`"sources": []`) whenever the textbook does not contain the answer.

---

## 1. Models & Stack Used

- **QA & Vision Transcription LLM**: `gemini-3.5-flash-lite` via the official `google-genai` SDK (`GEMINI_API_KEY`, Free Tier compatible, `temperature=0.0`, `thinking_level="MINIMAL"`).
- **Embeddings**: Local CPU `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim L2-normalized vectors) — zero external API calls or quota needed for indexing or query embeddings (~14 ms local retrieval).
- **Vector + Lexical Search**: `FAISS` (`IndexFlatIP`) + `BM25Okapi` (`rank-bm25`) fused with Reciprocal Rank Fusion (`k=60`), explicit reference pinning, and textbook-vocabulary fuzzy typo normalization.
- **Zero-Vision Runtime**: All 18 vector figures were cropped at 300 DPI (`data/figures/`) and transcribed into committed [`data/processed/figure_descriptions.json`](data/processed/figure_descriptions.json), so evaluators can run `POST /ask` immediately without needing a vision model call at query time (while `python -m app.ingestion.build_index --refresh-figures` remains available to re-generate descriptions via Gemini Vision).

---

## 2. Quickstart (Local Setup)

### Option A: One-Command Local Script (Recommended)
Run everything in one step—creating `.venv`, installing `requirements.txt`, checking `.env`, verifying/building the PDF index, running all `33` unit tests + offline `Recall@4`, and launching the FastAPI server:

```powershell
# Windows (PowerShell):
.\run.ps1

# Useful options:
.\run.ps1 -Port 8080 -Reload   # Use port 8080 with hot-reload for local dev
.\run.ps1 -Rebuild             # Force rebuild chunks.json + chunks.faiss from the PDF
.\run.ps1 -SkipTests           # Skip pytest & retrieval check for faster restarts
.\run.ps1 -NoServer            # Run setup + tests + Recall@4 only (do not start uvicorn)
```

```bash
# macOS / Linux (Bash):
chmod +x run.sh
./run.sh

# Same options:
./run.sh --port 8080 --reload
./run.sh --rebuild
./run.sh --skip-tests
./run.sh --no-server
```

### Option B: Manual Step-by-Step Setup

#### Step 1: Create Virtual Environment & Install Dependencies (Python 3.12 recommended)
```powershell
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

#### Step 2: Configure Environment Variables
Copy [`.env.example`](.env.example) to `.env` (gitignored) and set your Gemini API key:
```powershell
Copy-Item .env.example .env
# Edit .env and set:
# GEMINI_API_KEY=your_actual_key_here
```

#### Step 3: Inspect Extraction or Rebuild the Index (Optional — pre-built index included)
Pre-built [`data/processed/figure_descriptions.json`](data/processed/figure_descriptions.json), [`data/processed/chunks.json`](data/processed/chunks.json) (144 chunks), and [`data/index/chunks.faiss`](data/index/chunks.faiss) are included so the server starts immediately. To inspect or rebuild from `Machine_Learning_Essentials.pdf`:
```powershell
# Inspect extracted tables, figures, formulas, and page blocks:
python -m scripts.inspect_extraction

# Rebuild chunks.json + chunks.faiss using committed figure descriptions:
python -m app.ingestion.build_index

# Optional: Re-run Gemini Vision transcription over all 18 cropped 300-DPI PNGs too:
python -m app.ingestion.build_index --refresh-figures
```

#### Step 4: Run the FastAPI Server
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
# Note: On Windows, if port 8000 is temporarily reserved after stopping Docker Desktop, use --port 8080.
```
- **Interactive Web UI**: `http://127.0.0.1:8000/`
- **Health Check**: `GET http://127.0.0.1:8000/health`
- **OpenAPI Docs**: `http://127.0.0.1:8000/docs`

#### Step 5: Query `POST /ask`
The `POST /ask` endpoint strictly obeys the NidusLab assessment contract:
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```
Response:
```json
{
  "answer": "No, reject the loan. Following Figure 7.1.1 (Section 7.1 Decision Trees, PDF page 33), since Income > $40k is Yes, we move to the right branch (Debt ratio > 0.45?). Because a debt ratio of 0.5 is greater than 0.45 (Yes), the tree reaches the Reject leaf.",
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
- `page`: 1-based PDF page (`1..48`), accounting for the 4-page front-matter offset (`pdf_page = book_page + 4`).
- `type`: `"text" | "table" | "figure" | "formula"`.
- `label`: `"Table X.Y.Z"`, `"Figure X.Y.Z"`, `"(X.Y.Z)"` for numbered equations, or `""` for prose/worked examples.
- When the answer is not in the book, the chatbot states `"I don't know"` and returns `"sources": []`.

---

## 3. Main Architectural Choices

### 3.1 Reading All 15 Tables Without Losing Row/Column Structure
- Standard grid-line PDF table parsers fail on *Machine Learning Essentials* because 14 of the 15 tables use borderless LaTeX `booktabs` horizontal rules (`\toprule`, `\midrule`, `\bottomrule`), and `Table 5.3.1` (PDF p. 26) is a 2×2 confusion matrix with a rotated vertical `"Actual"` label.
- [`app/ingestion/table_extractor.py`](app/ingestion/table_extractor.py) anchors at each `Table X.Y.Z.` caption, locates horizontal vector rules, projects all word `[x0, x1]` intervals onto the X-axis to find true column gutters (`> 9.5 pt` whitespace gaps), recovers unnamed first columns (`Tables 3.5.1`, `4.4.1`, `6.2.1`, `7.2.1`) and `Table 5.3.1`'s 2×2 matrix, merges multi-line wrapped cells, and serializes each table as an intact Markdown table linked to its exact `label`, `caption`, `section`, and 1-based `page`.

### 3.2 Making All 18 Vector-Drawn Figures Searchable
- None of the 18 figures are embedded raster images (`page.get_images()` returns `0` across all 48 pages); every plot, flowchart, decision tree, and neural network diagram is drawn directly into the PDF with vector paths and floating text spans. Several answers exist *only* inside figures (e.g., `Figure 3.2.1`'s fitted equation `ŷ = 1.91x + 3.43`, `Figure 5.3.1`'s ROC `AUC = 0.86` vs. `0.95`, `Figure 7.1.1`'s loan decision thresholds, `Figure 8.1.1`'s `46` learned parameters).
- **How figures become searchable** ([`app/ingestion/figure_extractor.py`](app/ingestion/figure_extractor.py)):
  1. Each page is scanned for `Figure X.Y.Z.` captions (supporting multi-figure pages such as PDF pp. 27 and 39).
  2. The figure's vertical region `[fig_top, caption_bottom]` is bounded cleanly below the preceding body paragraph, section heading, shaded callout box, or prior figure caption (explicitly ignoring white `(1.0, 1.0, 1.0)` Matplotlib canvases so plots are never clipped).
  3. Each region is rendered at **300 DPI** to `data/figures/Figure_X_Y_Z.png`, and its bounding box is registered as an exclusion zone so floating axis numbers do not leak into prose chunks.
  4. Each PNG is paired with its caption and transcribed into a structured textual description recording every node, branch condition, legend entry, equation, axis label, and quantitative trend in [`data/processed/figure_descriptions.json`](data/processed/figure_descriptions.json) (regenerable anytime via `python -m app.ingestion.build_index --refresh-figures`).
  5. During chunking, the caption and full visual description are indexed together as a single `type="figure"` chunk with `label="Figure X.Y.Z"`.

### 3.3 Structure-Preserving Chunking (`144` Chunks)
- [`app/ingestion/chunker.py`](app/ingestion/chunker.py) enforces strict atomicity: **no table (15), figure (18), numbered formula (4), or `Worked Example` box is ever split across chunks**.
- Remaining prose paragraphs and `Definition` / `Key Idea` boxes are grouped strictly within the same `(PDF page, section)` up to **`1,600` characters (~350–400 tokens)** with a 1-block overlap when a single page's prose exceeds `1,600` characters. This size fits entire textbook subsections cleanly without diluting embeddings across unrelated topics or losing exact single-page attribution.

### 3.4 Hybrid Search & Deterministic Python Maths
- **Hybrid Retrieval** ([`app/retrieval/hybrid_retriever.py`](app/retrieval/hybrid_retriever.py)): Combines dense cosine similarity (`FAISS IndexFlatIP` over `BAAI/bge-small-en-v1.5`), lexical `BM25Okapi` (with hyphen/symbol sub-tokenization for terms like `k-NN`, `R^2`, `AUC`), explicit regex pinning (`Table X.Y.Z`, `Figure X.Y.Z`, `(X.Y.Z)`, `Section X.Y`, `Definition X.Y.Z`), and textbook-vocabulary fuzzy query normalization via Reciprocal Rank Fusion (`top_k=4` standalone, `top_k=5` on multi-turn follow-ups).
- **Deterministic AST Python Calculator** ([`app/qa/python_math.py`](app/qa/python_math.py)): Instead of trusting LLM mental arithmetic or unsafe `eval()`/`exec()`, Gemini calls the `evaluate_math` tool backed by a strict `ast` node whitelist supporting multi-line variable scripts, `+`, `-`, `*`, `/`, `**`, `sqrt`, `exp`, `log`, `log2`, `sigmoid`, and `softmax`.
- **Deterministic Citation & Abstention Enforcement** ([`app/qa/engine.py`](app/qa/engine.py)): Gemini returns `{"verdict", "answer", "used_chunk_ids"}`; Python maps `CHUNK_i` IDs directly to stored `SourceItem` metadata (making hallucinated page numbers or labels impossible) and forces `"sources": []` whenever `verdict == "unanswerable"`.

---

## 4. Post-Build Issues Identified & How They Were Handled

After the initial build passed baseline checks, hands-on interactive testing exposed four practical engineering issues. Each was diagnosed and resolved without weakening the strict `POST /ask` API contract:

1. **Preventing Token/Compute Waste on Empty Inputs (Zero-Compute Gate)**
   - *Issue identified*: Generating a polite conversational refusal via the LLM (or running query embeddings) on empty or whitespace-only submissions wastes API quota and compute on invalid input.
   - *How it was handled*: Enforced a strict software-engineering boundary at two levels: (a) the Web UI disables the Send button and blocks submission client-side on empty/whitespace input (`0` network calls), and (b) `validate_question()` runs as the very first line of `POST /ask` and `POST /ask/stream`, returning `HTTP 400 Bad Request` immediately before embeddings, FAISS, BM25, or Gemini are touched (verified by `assert_not_called()` unit tests in [`tests/test_api.py`](tests/test_api.py)).

2. **High End-to-End Query Latency (`12,901 ms` on `Figure 7.1.1` Loan Tree)**
   - *Issue identified*: In initial live UI testing, Mr. X's loan decision-tree question took `12,901.31 ms` (~12.9 s), which felt sluggish for interactive QA.
   - *How it was handled*: Stage-by-stage profiling showed local hybrid retrieval (`fastembed` + `FAISS` + `BM25` + RRF) took only **`13.9 ms`**, proving `99.8%` of latency came from Gemini's default internal thinking budget, `top_k=6` prompt size, multi-round sequential math tool calls, and `1.5s / 3.0s` retry backoffs. We enabled `ThinkingConfig(thinking_level="MINIMAL")`, reduced default `RETRIEVAL_TOP_K` from `6` to `4` after verifying `20 / 20 (100%)` Recall@4, instructed Gemini to batch multi-step calculations into a single multi-line `evaluate_math` script (~35% fewer tokens on math questions), and tightened transient retry backoff to `0.6s / 1.2s`. Loan-tree query latency dropped from **`12,901 ms` to `~1,606–2,174 ms` (6–8× faster)**.

3. **Incomplete Questions, Typos, Shorthand & Grammatical Mistakes**
   - *Issue identified*: Real users type fragments, abbreviations, and misspellings. Live testing revealed `"wat is data lekege in ml"` failed with `"I don't know"` (`sources: []`) despite `Definition 5.1.2 (Data leakage)` on PDF p. 24, because `"lekege"` missed exact BM25 tokens and `"ml"` weakened dense retrieval.
   - *How it was handled*: Added zero-LLM, `<1 ms` `HybridRetriever.normalize_query()` in [`app/retrieval/hybrid_retriever.py`](app/retrieval/hybrid_retriever.py), expanding common ML abbreviations (`ml` -> `machine learning`, `dl`, `nn`, `cv`, `knn`) and fuzzy-matching out-of-vocabulary alphabetic tokens against the 144-chunk textbook lexicon (`difflib.get_close_matches`, `0.80` cutoff for 4-letter words, `0.75` for 5+ letters) guarded by `FUZZY_STOPWORDS` (`fine`, `tune`, `finetune`, etc.) so out-of-book queries like `"how dose lora finetun llm"` never false-match textbook terms and still cleanly abstain.

4. **Multi-Turn Follow-Up Questions Under Strict Book-Only Grounding**
   - *Issue identified*: Users could not ask natural follow-ups (e.g., *"Explain it in a simpler way as if a high schooler would understand"*, *"Use real-life examples to explain"*, or *"What if it is 120 m² instead?"*) while keeping every answer strictly confined to the PDF without outside analogies or knowledge.
   - *How it was handled*: Rejected a 2-step LLM query-rewriter (which would double latency and free-tier API calls) in favor of **Strict Book-Only Mode**:
     - Added optional `history: list[ChatTurn] = []` to `AskRequest` (100% backward-compatible with stateless `POST /ask {"question": "..."}` calls).
     - Added deterministic carry-forward source pinning + short-query context hinting + same-section companion `Worked Example` pinning (so asking *"Give me a real-life example"* after discussing Bayes' theorem on p. 10 automatically surfaces the medical-test worked example on p. 11).
     - Added strict prompt rules in [`app/qa/prompts.py`](app/qa/prompts.py) allowing simpler everyday wording for book facts while **forbidding invented analogies/metaphors** (eliminating a `"practice test"` analogy caught during testing), permitting *only* examples present in the retrieved chunks (explicitly stating when the book has no example for a topic), preventing internal `CHUNK_i` tag leakage, and enforcing `"sources": []` if a follow-up pivots out-of-book.

---

## 5. Running with Docker (`Dockerfile` & Docker Compose)

The [`Dockerfile`](Dockerfile) builds a self-contained, non-root (`appuser`) production image on `python:3.12-slim` that pre-warms the local `BAAI/bge-small-en-v1.5` ONNX embedding cache at build time, packages the pre-built index and figure descriptions, sets default tuning (`RETRIEVAL_TOP_K=4`, `GEMINI_MODEL=gemini-3.5-flash-lite`), and registers a built-in `HEALTHCHECK` against `GET /health`. Your `GEMINI_API_KEY` is never baked into the image—it is injected at runtime.

### Option A: Using `Dockerfile` Directly (`docker build` & `docker run`)
```powershell
# 1. Make sure .env exists with your GEMINI_API_KEY (copied from .env.example):
Copy-Item .env.example .env

# 2. Build the Docker image from Dockerfile:
docker build -t niduslab-pdf-chatbot:latest .
# (Windows TLS/proxy note: if BuildKit metadata fetch fails with x509, pull base first:)
# docker pull python:3.12-slim
# docker build --pull=false -t niduslab-pdf-chatbot:latest .

# 3. Run the container (reads GEMINI_API_KEY from .env and exposes port 8000):
docker run -d --name niduslab-pdf-chatbot -p 8000:8000 --env-file .env niduslab-pdf-chatbot:latest

# Or pass the API key directly without an env file (or map a different host port like 8080):
# docker run --rm -p 8080:8000 -e GEMINI_API_KEY="your_key_here" niduslab-pdf-chatbot:latest

# 4. Verify container health and query the API:
docker ps --filter name=niduslab-pdf-chatbot
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Which algorithms are slow to scale to big data?"}'

# 5. View logs or stop & remove the container:
docker logs -f niduslab-pdf-chatbot
docker stop niduslab-pdf-chatbot && docker rm niduslab-pdf-chatbot
```

### Option B: Using Docker Compose ([`docker-compose.yml`](docker-compose.yml))
```powershell
# Build and start in detached mode (automatically reads .env):
docker compose up --build -d

# Check health status and stream logs:
docker compose ps
docker compose logs -f

# Stop and remove the container and network:
docker compose down
```

---

## 6. Bonus Features Included

- **Interactive Split-Pane Web UI (`GET /`)**: Client-side empty-input guard, multi-turn conversation memory (forwarded via `history` with New Chat reset), Server-Sent Events streaming (`POST /ask/stream`), clickable citation chips that display the exact cropped 300-DPI figure PNG (`/figures/{filename}`) or extracted Markdown table (`/api/preview/{type}/{label}`) alongside the answer, and live latency/token/cost badges (also returned via `X-Latency-Ms`, `X-Prompt-Tokens`, `X-Completion-Tokens`, and `X-Estimated-Cost-USD` headers on `POST /ask` without modifying the required JSON body).
- **Production Docker Container**: Pre-warmed `fastembed` cache, non-root execution, and automated `HEALTHCHECK` (see Section 5).

---

## 7. Running Automated Tests & Benchmarks

```powershell
# Run all 33 unit & integration tests:
pytest -v

# Verify offline retrieval recall@4 across the 20 answerable benchmark questions (20/20):
python -m scripts.evaluate --mode retrieval --top-k 4

# Run full 25-question live Gemini end-to-end benchmark:
python -m scripts.evaluate --mode live --delay 4.5
```

---

## 8. What Does Not Work Well Yet (Honest Limitations)

- **Cross-Page Definitions**: A few blocks span a PDF page boundary (for example, `Definition 7.2.1` begins at the bottom of PDF p. 34 and finishes at the top of p. 35). Because chunks are strictly bounded to a single PDF page to guarantee exact 1-based `page` citations, the continuation sentence sits in p. 35's prose chunk (mitigated when hybrid search retrieves adjacent chunks, though single-chunk reads see only p. 34).
- **Extreme Multi-Character Phonetic Misspellings**: `normalize_query()` reliably corrects typical 1–2 character typos (`lekege` -> `leakage`, `smothing` -> `smoothing`, `overfiting` -> `overfitting`), whereas heavily respelled short words below the `0.75` edit-similarity threshold (e.g., `"bayz"` for `"bayes"`, ratio `0.67`) are intentionally left untouched to prevent false-snapping out-of-book acronyms (`lora`, `rlhf`), relying on surrounding normalized keywords in the query.
- **Book-Specific Layout Heuristics**: The `booktabs` rule finder, callout RGB filters, and running-header crop thresholds (`y < 44`, `y > 676`) are calibrated specifically for the *Machine Learning Essentials* layout and would need generalization for arbitrarily formatted PDFs.
- **Free-Tier Upstream API Quotas & Spikes**: Under burst concurrency, free-tier `GEMINI_API_KEY` limits or transient Google `503 UNAVAILABLE` spikes can add a `0.6s` retry or return HTTP `502` once retries are exhausted.
