# AI Usage Disclosure

Per the NidusLab task guidelines, here is an honest account of how AI tools were used while building this project.

## 1. AI Tools Used & Purpose
- **Google Antigravity (Gemini models)** inside the IDE workspace: used as a pair-architect and coding assistant for designing the phased architecture, drafting modular PyMuPDF extraction/retrieval/FastAPI code, writing pytest unit tests, generating initial drafts of the documentation, and visually inspecting cropped figure PNGs to populate `data/processed/figure_descriptions.json`.

## 2. Division of Work (AI-Generated vs. Developer-Driven)
- **Developer Decisions & Oversight**:
  - Defined all core architectural constraints, selected the **Gemini Flash (`gemini-3.5-flash-lite`, upgraded from `gemini-2.5-flash` after deprecation `404` and from `gemini-3.5-flash` after hitting its 20 RPD Free Tier ceiling) + local `fastembed` (`BAAI/bge-small-en-v1.5`)** stack, decided on **Option B** equation labels (e.g., `"(2.2.1)"`) for `type: "formula"` sources, and mandated the **zero-compute pre-pipeline empty-input gate** (blocking empty input in both UI and `POST /ask` HTTP `400` before spending any tokens).
  - Reviewed and approved the phased Implementation Plan before execution, audited extracted tables/figures via `scripts/inspect_extraction.py`, and enforced strict scope gating (completing and verifying Phases 1–7 before optional Phase 8 bonuses).
- **Mostly AI-Written (Reviewed & Tested)**:
  - Boilerplate scaffolding (`config.py`, `schemas.py`), PyMuPDF coordinate heuristics (`table_extractor.py`, `figure_extractor.py`, `pdf_parser.py`), AST math interpreter (`python_math.py`), hybrid RRF retriever (`hybrid_retriever.py`), FastAPI endpoints (`main.py`), and unit test files.

## 3. One AI Idea Rejected & Why
- **Rejected Idea**: During initial planning, the AI suggested two choices that I rejected:
  1. Handling empty questions by letting them return a polite conversational refusal message (and initially leaving formula `label` blank `""`).
  2. Using an open-ended Python `exec()` or only regex-matched templates for calculations.
- **Why Rejected**: Allowing empty questions to reach the API response layer wastes tokens/compute on invalid input—so I replaced it with a strict zero-compute pre-pipeline validation block (`400 Bad Request` at the API boundary + client-side submit blocking in the UI). For formulas, I chose Option B (`"(2.2.1)"`) so numbered equations are explicitly traceable in `sources`.

## 4. Mistakes the AI Made & How We Found Them
1. **White Matplotlib Backgrounds Mistaken for Callout Boxes**:
   - *What happened*: In `figure_extractor.py`, the AI matched shaded callout boxes using only `abs(fill[0] - 0.99) < 0.03` to detect amber `Key Idea` boxes. Every matplotlib plot has a white background rectangle `(1.0, 1.0, 1.0)` whose red channel (`1.0`) matched `< 0.03`, pushing the figure crop boundary down to the caption and clipping 14 out of 18 plots to ~137 px height while leaking axis ticks into prose blocks.
   - *How it was found*: Caught immediately by running `pytest tests/test_extraction.py` (`assert pix.height > 150` failed) and inspecting `scripts/inspect_extraction.py` block dumps on PDF p. 16. Fixed by explicitly skipping white `(>0.98, >0.98, >0.98)` fills and checking all 3 RGB channels.
2. **Table Column & Row-Wrap Bugs (`Table A.1.1` and `Table 8.2.1`)**:
   - *What happened*: Header-only midpoint estimation split `Linear / logistic re-` across columns in `Table A.1.1`, and a lowercase row-continuation heuristic merged `tanh` into the `Sigmoid` row in `Table 8.2.1`.
   - *How it was found*: Caught by printing all 15 reconstructed Markdown tables in full during Phase 2 inspection and fixed using 1D all-word gutter projection (`> 9.5 pt`) plus explicit lowercase start handling.
3. **Windows `hf-xet` Model Download Hang**:
   - *What happened*: `fastembed`'s initial HuggingFace model download stalled indefinitely at 20% under `hf-xet` on Windows.
   - *How it was found*: Observed during `build_index` execution and resolved by setting `HF_HUB_DISABLE_XET=1` in `hybrid_retriever.py`, bringing download time down to 2 seconds.
4. **Deprecated Model ID (`gemini-2.5-flash`) & AFC Warning**:
   - *What happened*: The initial config targeted `gemini-2.5-flash` and passed a raw Python function to `tools=[...]`, triggering a `404 NOT_FOUND` on live API testing and a `google-genai` AFC warning.
   - *How it was found*: Caught by running a 1-question live smoke test and initial benchmark run. Fixed by switching to `gemini-3.5-flash-lite`, adding an explicit HTTP timeout, aborting immediately on `PerDay` quota errors, and declaring `evaluate_math` with `types.FunctionDeclaration`.
