# AI Usage Disclosure

Per the NidusLab assessment instructions (*"We do not care who typed the code. We care that you understand it. Tell us honestly how you used AI."*), this document explains how AI tools were used, which architectural and product decisions were driven by the developer, which AI suggestions were rejected, and what AI mistakes were caught and fixed.

---

## 1. Which AI Tools Were Used & What For

- **Google Antigravity IDE Agent (Gemini models)**:
  - Used as a pair-architect and coding assistant to draft the phased implementation plan, scaffold modular PyMuPDF layout parsers (`pdf_parser.py`, `table_extractor.py`, `figure_extractor.py`), implement the `FAISS` + `BM25Okapi` RRF retriever (`hybrid_retriever.py`), build the AST-whitelisted Python calculator (`python_math.py`), wire FastAPI endpoints and the split-pane Web UI (`main.py`, `index.html`), write the 33 `pytest` tests, and draft documentation.
- **`gemini-3.5-flash-lite` (`google-genai` SDK)**:
  - Used as the runtime grounded QA + tool-calling engine (`app/qa/engine.py`) and for optional `--refresh-figures` vision transcription of the 18 cropped 300-DPI vector figures (`data/processed/figure_descriptions.json`).

---

## 2. Which Parts AI Mostly Wrote vs. Developer-Driven Parts

### Developer-Driven Architecture, Decisions & Iterative QA
- **Stack & Cost/Quota Architecture**: Selected Gemini Flash (`gemini-3.5-flash-lite` after diagnosing `gemini-2.5-flash` deprecation `404` and `gemini-3.5-flash` 20 RPD free-tier quota limits) paired with **local CPU `fastembed` (`BAAI/bge-small-en-v1.5`)** so indexing and query embeddings consume zero external API quota.
- **Zero-Compute Empty-Input Gate**: Overrode the initial conversational fallback idea and mandated that empty or whitespace-only inputs be blocked client-side in the UI and rejected synchronously with `HTTP 400 Bad Request` at the top of `POST /ask` and `POST /ask/stream` before touching embeddings, retrieval, or Gemini.
- **Traceable Formula Citations**: Chose **Option B** equation labels (`"(2.2.1)"`, `"(2.3.1)"`, `"(3.1.1)"`, `"(4.1.1)"`) on `type: "formula"` sources so numbered formulas are explicitly verifiable rather than blank.
- **Scope Discipline & Dev Workflow**: Gated optional Phase 8 bonus features behind full Phase 1–7 completion, verified Docker containerization end-to-end, and switched back to local `uvicorn --reload` during iterative refinement to avoid unnecessary Docker rebuild overhead.
- **Hands-On Post-Build Testing & Product Refinements**:
  1. Identified the `12,901 ms` interactive latency on `Figure 7.1.1` in the Web UI and drove the latency profiling and 6–8× optimization (`thinking_level="MINIMAL"`, `top_k=4`, single-script math batching).
  2. Tested noisy, incomplete, and misspelled queries (`"wat is data lekege in ml"`), driving the textbook-vocabulary fuzzy query normalizer.
  3. Identified the lack of multi-turn follow-ups and specified **Strict Book-Only Mode**—allowing reading-level simplification (e.g., for a high schooler) and book-only examples while prohibiting any outside knowledge or invented analogies.

### Mostly AI-Written (Reviewed, Audited & Tested)
- PyMuPDF coordinate geometry (`table_extractor.py`, `figure_extractor.py`, `pdf_parser.py`), atomic chunker (`chunker.py`), RRF + pinning retrieval logic (`hybrid_retriever.py`), AST arithmetic sandbox (`python_math.py`), FastAPI endpoints + SSE streaming UI (`main.py`, `index.html`), and the `pytest` / `scripts/evaluate.py` harnesses.

---

## 3. AI Ideas Rejected & Why

1. **Polite Conversational Response on Empty Questions (Rejected)**
   - *AI suggestion*: Early in planning, returning a friendly chatbot reminder explaining what to ask from the textbook when an empty question is submitted.
   - *Why rejected*: Even a short LLM or pipeline call on empty input wastes tokens and compute on invalid requests. Applying strict software-engineering validation at the boundary (`disabled` submit button in UI + synchronous pre-pipeline `HTTP 400` gate in FastAPI) guarantees zero token cost on bad input.

2. **Two-Step LLM Query-Rewriter for Follow-Up Questions (Rejected)**
   - *AI option presented during follow-up planning*: Running a separate first Gemini call to rewrite follow-ups like *"Explain it simpler"* into standalone search queries before running retrieval and the main QA Gemini call.
   - *Why rejected*: A 2-call LLM pipeline would add `+1.5s to +2.5s` latency per follow-up (undoing our latency optimization) and **double free-tier API quota usage**. Instead, I chose **Option 1 (Deterministic Carry-Forward Source Pinning + Single-Call Strict Book-Only Prompt)**, achieving multi-turn follow-ups in `< 1 ms` extra retrieval overhead and a single LLM call while preserving 100% backward compatibility with stateless `POST /ask`.

3. **Unrestricted Python `exec()` or Fixed Regex Math Templates (Rejected)**
   - *Why rejected*: Raw `exec()` on LLM-generated code is a severe security risk, whereas hardcoded regex templates break on novel multi-step word problems (such as changing disease prevalence in Bayes' theorem or averaging filtered rows from `Table 1.2.1`). A custom `ast` node whitelist (`python_math.py`) gives full multi-step arithmetic flexibility with zero arbitrary code execution risk.

---

## 4. Mistakes the AI Made & How They Were Found

1. **White Matplotlib Plot Backgrounds Mistaken for Shaded Callout Boxes**
   - *Mistake*: In `figure_extractor.py`, the AI checked `abs(fill[0] - 0.99) < 0.03` (red channel only) to detect amber `Key Idea` boxes above figures. Because Matplotlib plots have a white `(1.0, 1.0, 1.0)` background rectangle (`1.0 - 0.99 = 0.01 < 0.03`), the cropper treated the plot canvas itself as an upper obstacle, clipping 14 of 18 figures down to ~137 px caption strips and leaking plot axis ticks into prose on PDF p. 16.
   - *How found*: Caught immediately by `pytest tests/test_extraction.py` (`assert pix.height > 150` failed) and inspecting `scripts/inspect_extraction.py`. Fixed by skipping white `(>0.98, >0.98, >0.98)` fills and checking all three RGB channels.

2. **LaTeX `booktabs` Column & Row-Wrap Bugs (`Table A.1.1` & `Table 8.2.1`)**
   - *Mistake*: Header-midpoint column boundaries split wrapped algorithm names across columns in `Table A.1.1`, and a lowercase continuation heuristic merged the `tanh` row into `Sigmoid` in `Table 8.2.1`.
   - *How found*: Caught by printing all 15 extracted Markdown tables via `scripts/inspect_extraction.py` before building the index; fixed with 1D all-word gutter projection (`> 9.5 pt` gap) and explicit lowercase start handling.

3. **Typo Retrieval Failure on `"wat is data lekege in ml"`**
   - *Mistake*: Without query normalization, hybrid FAISS + BM25 search failed to retrieve `Definition 5.1.2 (Data leakage)` on PDF p. 24 when `"leakage"` was misspelled `"lekege"` alongside `"ml"` shorthand, causing a false `"I don't know"`.
   - *How found*: Caught during live noisy-input testing; fixed by adding `HybridRetriever.normalize_query()` with ML shorthand expansion and stopword-guarded textbook-lexicon fuzzy matching.

4. **Invented `"practice test"` Classroom Analogy During High-Schooler Follow-Up**
   - *Mistake*: During initial testing of multi-turn follow-ups (*"Explain overfitting in a simpler way as if a high schooler would understand"*), the model introduced a *"practice test vs. real exam"* analogy not present anywhere in *Machine Learning Essentials*, and leaked an internal `(CHUNK_1)` tag in prose.
   - *How found*: Caught by inspecting live multi-turn outputs against PDF p. 16 word-for-word; fixed by adding explicit anti-analogy and no-`CHUNK_i`-tag rules in `app/qa/prompts.py` plus companion `Worked Example` pinning in `hybrid_retriever.py`.

5. **Default Gemini Thinking Latency (`12.9s`), Deprecated `gemini-2.5-flash` ID & Windows `hf-xet` Hang**
   - *Mistake*: Initial defaults hit a `404` on deprecated `gemini-2.5-flash`, stalled at 20% downloading `fastembed` weights via `hf-xet` on Windows, and left default Gemini thinking enabled (causing `12.9s` responses on `Figure 7.1.1`).
   - *How found*: Caught through live Web UI latency telemetry and CLI smoke tests; resolved with `gemini-3.5-flash-lite`, `HF_HUB_DISABLE_XET=1`, and `ThinkingConfig(thinking_level="MINIMAL")`.
