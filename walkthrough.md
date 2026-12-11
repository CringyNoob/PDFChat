# Walkthrough: NidusLab PDF Chatbot (*Machine Learning Essentials*)

All 8 phases of the approved Implementation Plan have been built and verified in `d:\Chatbot`.

## 1. What Was Built

| Component | Key Files | Purpose |
| --- | --- | --- |
| **Config & Strict Schemas** | [config.py](file:///d:/Chatbot/app/config.py), [schemas.py](file:///d:/Chatbot/app/schemas.py), [.env.example](file:///d:/Chatbot/.env.example) | Typed settings, exact `POST /ask` contract (`section`, `page` 1..48, `type`, `label` supporting `"Table X.Y.Z"`, `"Figure X.Y.Z"`, `"(X.Y.Z)"`, or `""`), and zero-compute input validator. |
| **Multi-Modal PDF Extraction** | [pdf_parser.py](file:///d:/Chatbot/app/ingestion/pdf_parser.py), [table_extractor.py](file:///d:/Chatbot/app/ingestion/table_extractor.py), [figure_extractor.py](file:///d:/Chatbot/app/ingestion/figure_extractor.py), [text_utils.py](file:///d:/Chatbot/app/ingestion/text_utils.py) | Extracts all 48 PDF pages (stripping running headers/footers to fix the 4-page printed offset), reconstructs all **15 LaTeX `booktabs` / confusion-matrix tables** into Markdown, crops all **18 vector figures** at 300 DPI (`data/figures/`), and extracts all **4 numbered formulas** plus intact callout boxes. |
| **Figure Index & Atomic Chunker** | [figure_descriptions.json](file:///d:/Chatbot/data/processed/figure_descriptions.json), [chunker.py](file:///d:/Chatbot/app/ingestion/chunker.py), [build_index.py](file:///d:/Chatbot/app/ingestion/build_index.py) | Committed searchable descriptions for all 18 figures (enabling zero-vision runtime, plus `--refresh-figures` Gemini Vision option) and **144 atomic & page-bounded chunks** ([chunks.json](file:///d:/Chatbot/data/processed/chunks.json)). |
| **Hybrid Retrieval Engine** | [hybrid_retriever.py](file:///d:/Chatbot/app/retrieval/hybrid_retriever.py) | Combines local CPU `fastembed` (`BAAI/bge-small-en-v1.5`) `FAISS` (`IndexFlatIP`) dense search + `BM25Okapi` lexical search + explicit reference pinning via Reciprocal Rank Fusion (`k=60`). |
| **Grounded QA & AST Math Tool** | [python_math.py](file:///d:/Chatbot/app/qa/python_math.py), [prompts.py](file:///d:/Chatbot/app/qa/prompts.py), [engine.py](file:///d:/Chatbot/app/qa/engine.py) | Custom AST-whitelisted Python arithmetic evaluator (no `eval`/`exec`), `gemini-3.5-flash-lite` tool-calling loop, deterministic `CHUNK_i -> SourceItem` citation mapper, and hard-enforced `sources: []` on `unanswerable` verdicts. |
| **FastAPI Service & Bonus UI/Docker** | [main.py](file:///d:/Chatbot/app/main.py), [index.html](file:///d:/Chatbot/app/static/index.html), [Dockerfile](file:///d:/Chatbot/Dockerfile), [.dockerignore](file:///d:/Chatbot/.dockerignore) | Strict `POST /ask` + zero-compute HTTP `400` gate + `GET /health` + Phase 8 bonus split-pane Web UI (`GET /`), SSE streaming (`POST /ask/stream`), cropped figure/table previews (`/figures/...`, `/api/preview/...`), client-side empty-input blocking, browser chat history, and latency/token/cost telemetry headers. |
| **Benchmark & Required Docs** | [benchmark_questions.json](file:///d:/Chatbot/tests/benchmark_questions.json), [evaluate.py](file:///d:/Chatbot/scripts/evaluate.py), [README.md](file:///d:/Chatbot/README.md), [ARCHITECTURE.md](file:///d:/Chatbot/ARCHITECTURE.md), [TEST_REPORT.md](file:///d:/Chatbot/TEST_REPORT.md), [AI_USAGE.md](file:///d:/Chatbot/AI_USAGE.md) | 25-question benchmark suite across all 5 categories, automated retrieval + live evaluation runner, and all 4 required NidusLab markdown deliverables. |

---

## 2. Verification Summary

- **Unit & Integration Test Suite (`.venv\Scripts\pytest -v`)**: **29 / 29 PASSED** in `12.75s`:
  - `tests/test_schemas.py` (4/4): page bounds `1..48`, Option B formula labels `"(2.2.1)"`, strict JSON shape.
  - `tests/test_extraction.py` (1/1): exact 15 tables, 18 300-DPI PNG figures, 4 numbered formulas, intact PDF p. 16 house-price worked example, stripped running headers.
  - `tests/test_chunker.py` (1/1): atomic tables/figures/formulas/examples and verified figure-only facts.
  - `tests/test_retrieval.py` (10/10): 100% top-5 recall across Mr. X's 4 disaster questions, figure-only equations/AUCs, formulas, and confusion matrix.
  - `tests/test_math_tool.py` (8/8): exact textbook calculations (`\$179,500`, Bayes 10% prevalence, fraud precision/recall/F1, sigmoid/softmax, 46 MLP params) + blocked unsafe AST payloads (`__import__`, `open`, dunder access, oversized exponents).
  - `tests/test_api.py` (5/5): exact `POST /ask` JSON contract, zero-compute HTTP `400` gate verified with `assert_not_called()` on both `POST /ask` and `POST /ask/stream`, HTTP `422`/`502`/`503` error handling, Web UI rendering, figure PNG serving + path-traversal blocking, and SSE streaming.
- **Offline Retrieval Benchmark (`--mode retrieval`)**: **20 / 20 (100%)** answerable recall@6 across `text`, `table`, `figure`, and `calculation`.
- **Live 25-Question Gemini Benchmark (`--mode live`, `gemini-3.5-flash-lite`)**:
  - **25 / 25 HTTP `200 OK`**
  - **25 / 25 Citation Accuracy (100%)** — including **5 / 5** partial-mention & out-of-book traps cleanly returning `"sources": []`
  - **25 / 25 Human-Verified Semantic Accuracy** (`23 / 25` strict automated substring match; details and 5 honest documented failure/debugging cases recorded in [TEST_REPORT.md](file:///d:/Chatbot/TEST_REPORT.md))
  - **Mr. X's 4 Failure Cases (`TB1`, `F1`, `C1`, `TB2`)**: **4 / 4 PASS**
- **Docker Note**: [Dockerfile](file:///d:/Chatbot/Dockerfile) and [.dockerignore](file:///d:/Chatbot/.dockerignore) are ready (`python:3.12-slim`); live `docker build` was skipped only because the local Docker Desktop daemon is currently stopped.

---

## 3. Running Locally for Your Demo Video

```powershell
# 1. Start the FastAPI server + Web UI:
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000

# 2. Open the interactive Web UI in your browser:
#    http://127.0.0.1:8000/

# 3. Or test POST /ask directly from PowerShell:
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType "application/json" `
  -Body '{"question": "House-price model: 70 m², 5 years old. Price?"}' | ConvertTo-Json -Depth 5
```
