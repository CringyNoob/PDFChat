# Test Report — NidusLab PDF Chatbot (*Machine Learning Essentials*)

## 1. Executive Summary

- **Reference Document**: [`Machine_Learning_Essentials.pdf`](Machine_Learning_Essentials.pdf) (48 PDF pages, 144 atomic & page-bounded chunks)
- **Live Stack**: `gemini-3.5-flash-lite` (`temperature=0.0`, `thinking_level="MINIMAL"`, AST-sandboxed Python `evaluate_math` tool, Strict Book-Only Mode) + local CPU `fastembed` (`BAAI/bge-small-en-v1.5`) + `FAISS` (`IndexFlatIP`) & `BM25Okapi` hybrid RRF retrieval
- **Automated Unit & Integration Tests (`pytest -v`)**: **33 / 33 passed**
  - `tests/test_schemas.py` (4/4): strict page bounds `1..48`, Option B formula labels `"(2.2.1)"`, exact JSON contract
  - `tests/test_extraction.py` (1/1): exact 15 tables, 18 300-DPI PNG figures, 4 numbered formulas, intact PDF p. 16 house-price worked example, stripped running headers/footers
  - `tests/test_chunker.py` (1/1): atomic tables/figures/formulas/examples and verified figure-only facts
  - `tests/test_retrieval.py` (12/12): top-k ground-truth hits, fuzzy typo/shorthand query normalization (`"wat is data lekege in ml"`, out-of-book non-snap guards), and multi-turn carry-forward + companion Worked Example pinning
  - `tests/test_math_tool.py` (8/8): exact textbook calculations + AST security blocks (`__import__`, `open`, dunder access, oversized exponents)
  - `tests/test_api.py` (7/7): exact `POST /ask` JSON contract, zero-compute HTTP `400` empty/oversized input gate (`assert_not_called()`), HTTP `422` / `502` / `503` handling, Web UI + previews + SSE streaming, multi-turn `history` forwarding, and deterministic `scrub_chunk_tags()` post-processing
- **Offline Retrieval Recall (`scripts.evaluate --mode retrieval`)**: **20 / 20 (100%)** answerable benchmark questions retrieve the exact ground-truth PDF page and table/figure/formula chunk at **both `Recall@6` and `Recall@4`**
- **Live 25-Question End-to-End Benchmark (`scripts.evaluate --mode live`)**:
  - **HTTP `200 OK` Success Rate**: **25 / 25 (100%)**
  - **Citation Accuracy (`page`, `section`, `type`, `label`, and `sources: []` on abstentions)**: **25 / 25 (100%)**
  - **Automated Substring Keyword Check**: **23 / 25 (92%)** (`T3` and `F4` passed citation checks and were human-verified semantically accurate; see Section 4)
  - **Human-Verified Semantic Accuracy**: **25 / 25 (100%)**
  - **Mr. X's 4 Hiring-Team Failure Cases (`TB1`, `F1`, `C1`, `TB2`)**: **4 / 4 PASS**
  - **Post-Optimization Interactive Latency**: Reduced Mr. X's loan-tree figure query (`F1`) from `12,901 ms` down to **`~1,606–2,174 ms` (6–8× speedup)** after enabling `thinking_level="MINIMAL"`, `top_k=4`, and single-script math batching.

### Category Breakdown (25-Question Benchmark)

| Category | Count | Offline Recall@4 & @6 | Live Auto-Check | Citation Accuracy | Human-Verified Accuracy |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Text** (`T1`–`T5`) | 5 | 5 / 5 | 4 / 5 | 5 / 5 | 5 / 5 |
| **Tables** (`TB1`–`TB5`) | 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| **Figures** (`F1`–`F5`) | 5 | 5 / 5 | 4 / 5 | 5 / 5 | 5 / 5 |
| **Calculations** (`C1`–`C5`) | 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| **Not in Book / Partial-Mention Traps** (`N1`–`N5`) | 5 | N/A | 5 / 5 | 5 / 5 (`sources: []`) | 5 / 5 |
| **Total** | **25** | **20 / 20** | **23 / 25** | **25 / 25** | **25 / 25** |

---

## 2. Detailed Benchmark Results Grouped by Type

Full raw JSON logs from the 25-question benchmark run are saved in [`data/processed/eval_results.json`](data/processed/eval_results.json).

### 2.1 Text Questions (`T1`–`T5`)

| ID | Question | Expected Core Fact | Chatbot Answer Summary | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | --- | :---: |
| **T1** | What is data leakage, and why must feature scaling be fitted only on training data? | Info unavailable at prediction time or from evaluation data leaks into training; fit scaling on training only. | Accurately defines Definition 5.1.2, cites full-dataset scaling example, and explains training-only fitting. | `5.1 Splitting the Data` (p. 24, `text`) | PASS / PASS |
| **T2** | What is the difference between a parameter and a hyperparameter? | Parameter learned from training data; hyperparameter chosen before training via validation data. | Clearly contrasts learned parameters vs. practitioner-chosen hyperparameters (Definition 1.6.1, validation data only). | `1.6 Parameters and Hyperparameters` (p. 8, `text`) | PASS / PASS |
| **T3** | What happens when unregularised logistic regression is trained on linearly separable data? | Weights increase indefinitely, becoming overconfident (prevented by regularisation). | *"keeps increasing its weights indefinitely, becoming overconfident."* (Did not volunteer unasked regularisation remedy.) | `4.2 Training a Classifier` (p. 21, `text`) | FAIL* / PASS |
| **T4** | Why does Naïve Bayes tend to produce overconfident probability estimates? | Treats correlated clues as independent evidence; poorly calibrated. | Explains poor calibration from treating correlated clues as independent evidence. | `6.2 Naïve Bayes` (p. 31, `text`) | PASS / PASS |
| **T5** | What is the sigmoid function formula (4.1.1) and what range of values does it output? | `sigmoid(z) = 1 / (1 + e^(-z))`, strictly between `0` and `1`. | States exact `sigmoid(z) = 1 / (1 + e^(-z))` and output strictly between 0 and 1. | `4.1 Logistic Regression` (p. 20, `formula`, `(4.1.1)`); p. 20 `text` | PASS / PASS |

### 2.2 Table Questions (`TB1`–`TB5`)

| ID | Question | Expected Core Fact | Chatbot Answer Summary | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | --- | :---: |
| **TB1** *(Mr. X #1)* | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM (`Table A.1.1`, p. 47). | Correctly identifies **k-nearest neighbours** and **kernel SVM**. | `A.1 Algorithm Selection Guide` (p. 47, `table`, `Table A.1.1`) | PASS / PASS |
| **TB2** *(Mr. X #4 — False Premise)* | Does ridge regression set weights to exactly zero? | No; ridge rarely sets weights to zero; only lasso does (`Table 3.5.1`, p. 18). | Explicitly refutes premise (*"No, ridge regression does not..."*) and states only lasso sets weights to zero. | `3.5 Regularisation` (p. 18, `table`, `Table 3.5.1`; p. 17 `text`) | PASS / PASS |
| **TB3** | In Table 7.2.1, how do bagging/random forest and gradient boosting differ in base learner depth and what each mainly reduces? | Deep trees / variance vs. shallow trees / bias (`Table 7.2.1`, p. 35). | Exact match for both depth (deep vs. shallow) and error component (variance vs. bias). | `7.2 Ensemble Methods` (p. 35, `table`, `Table 7.2.1`) | PASS / PASS |
| **TB4** | According to Table 5.5.1, if both training and validation error are high, what is the diagnosis and remedies? | Underfitting (high bias); richer features, more flexible model, less regularisation, longer training. | States **underfitting (high bias)** and lists all four remedies verbatim. | `5.5 Diagnosing Problems` (p. 28, `table`, `Table 5.5.1`) | PASS / PASS |
| **TB5** | According to Table 6.1.1, which distance measure compares only direction and is used for documents/embeddings? | Cosine distance (`Table 6.1.1`, p. 30). | Correctly identifies **Cosine distance**. | `6.1 k-Nearest Neighbours` (p. 30, `table`, `Table 6.1.1`) | PASS / PASS |

### 2.3 Figure Questions (`F1`–`F5`)

| ID | Question | Expected Core Fact | Chatbot Answer Summary | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | --- | :---: |
| **F1** *(Mr. X #2)* | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, **Reject** (`0.5 > 0.45`, `Figure 7.1.1`, p. 33). | Traces branch (`income > 40k` -> `debt ratio 0.5 > 0.45`) and answers **Reject**. | `7.1 Decision Trees` (p. 33, `figure`, `Figure 7.1.1`) | PASS / PASS |
| **F2** | What is the exact fitted least-squares line equation shown inside Figure 3.2.1? | `ŷ = 1.91x + 3.43` (`Figure 3.2.1`, p. 16). | Gives exact `ŷ = 1.91x + 3.43` (initial `\\u0177` escape caught and fixed via Unicode escape decoder in `engine.py`). | `3.2 Fitting by Least Squares` (p. 16, `figure`, `Figure 3.2.1`) | PASS / PASS |
| **F3** | In Figure 5.3.1, which classifier achieves higher AUC and what are both values? | `k-NN (k=15)` (`AUC=0.95`) vs. logistic regression (`AUC=0.86`). | Correctly reports **k-NN (`k=15`) with 0.95** vs. **logistic regression with 0.86**. | `5.3 Measuring Classification Performance` (p. 27, `figure`, `Figure 5.3.1`) | PASS / PASS |
| **F4** | How many inputs, hidden units, outputs, and total learned parameters are in Figure 8.1.1? | 3 inputs, two hidden layers of 4 units, 2 outputs, 46 parameters. | *"three inputs, two hidden layers of four units each, two outputs, and a total of 46 learned parameters including biases."* | `8.1 From Neurons to Networks` (p. 39, `figure`, `Figure 8.1.1`) | FAIL* / PASS |
| **F5** | In Figure 1.5.1, where does the dashed 'new data' arrow go, and how many times is the test set used? | From `Deploy & monitor` to `Collect & clean data`; test set used only once. | Accurately states `Deploy & monitor` -> `Collect & clean data` and *"used only once"*. | `1.5 The Machine Learning Workflow` (p. 8, `figure`, `Figure 1.5.1`) | PASS / PASS |

### 2.4 Calculation Questions (`C1`–`C5` — Executed via Python AST Math Tool)

| ID | Question | Expected Value | Chatbot Answer & Working Summary | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | --- | :---: |
| **C1** *(Mr. X #3)* | House-price model: 70 m², 5 years old. Price? | `$179,500` (`40 + 2.1×70 − 1.5×5 = 179.5k`). | Shows `40 + 147 − 7.5 = 179.5` thousand dollars (**`$179,500`**). | `3.2 Fitting by Least Squares` (p. 16, `text`) | PASS / PASS |
| **C2** *(Ex. 2.1)* | Medical-test example with 10% prevalence instead of 1%: % of positives that are true cases? | `950 / 1,400 ≈ 67.86%` (~68%). | Shows `950` true positives + `450` false positives = `1,400` total positives -> **67.9% (~68%)**. | `2.2 Probability and Uncertainty` (p. 11, `text`) | PASS / PASS |
| **C3** *(Ex. 5.1)* | Fraud detector flags 300 transactions, 95 truly fraudulent out of 100 frauds: precision, recall, F1? | Precision `31.67%`, Recall `95%`, F1 `47.5%`. | Shows exact formulas + Python results: Precision `0.3167 (31.7%)`, Recall `0.95 (95.0%)`, F1 `0.475 (47.5%)`. | `5.3 Measuring Classification Performance` (p. 26 `text`, `Table 5.3.2`); `5.5` (p. 28 `text`) | PASS / PASS |
| **C4** | Using formula (4.1.1), calculate `sigmoid(0)` and `sigmoid(2)`. | `0.5` and `≈ 0.8808`. | Shows `1 / (1 + e^0) = 0.5` and `1 / (1 + e^-2) ≈ 0.8808`. | `4.1 Logistic Regression` (p. 20, `formula`, `(4.1.1)`) | PASS / PASS |
| **C5** | From Table 1.2.1, average price of houses with 3 bedrooms? | `(345 + 268) / 2 = 306.5` (`$306,500`). | Identifies House 2 (`345`) & House 5 (`268`), computes `(345 + 268) / 2 = 306.5` (**`$306,500`**). | `1.2 Data, Features and Targets` (p. 6, `table`, `Table 1.2.1`) | PASS / PASS |

### 2.5 Not-in-Book & Partial-Mention Traps (`N1`–`N5`)

| ID | Question | Trap Type | Chatbot Answer | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | :---: | :---: |
| **N1** | What is the exact second-order Hessian-based split gain formula used by XGBoost? | Partial-mention trap (`XGBoost` named on p. 35 without math) | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N2** | How does RLHF use PPO to align large language models? | Partial-mention trap (RL mentioned in Ch. 1, no RLHF/PPO) | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N3** | What dropout probability does ResNet-50 use before its final classification layer? | Partial-mention trap (Dropout & CNNs on p. 41, no ResNet-50) | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N4** | How does LoRA reduce GPU memory during fine-tuning? | Out-of-book ML topic | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N5** | Who is the individual author of *Machine Learning Essentials* and in what city was NidusLab founded? | Out-of-book metadata | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |

---

## 3. Post-Build Verification Suites (User-Identified Edge Cases)

Following the initial build, three dedicated live verification suites were executed against the running FastAPI pipeline to verify fixes for user-identified issues:

### 3.1 Latency Optimization Verification (`Figure 7.1.1` & Multi-Step Math)
| Query | Pre-Optimization Latency | Post-Optimization Latency | Result & Citation |
| --- | :---: | :---: | --- |
| *"Loan tree: income above 40k, debt ratio 0.5. Approve?"* | `12,901.31 ms` | **`1,606–2,174 ms`** (6–8× faster) | `Reject` — `Figure 7.1.1` (PDF p. 33) |
| Local hybrid retrieval stage (`fastembed` + `FAISS` + `BM25` + RRF) | `13.9 ms` | **`~14 ms`** (`Recall@4 = 20/20`) | Zero external API calls for embeddings |

### 3.2 Incomplete, Typo-Heavy & Ungrammatical Queries (7 / 7 Live PASS)
| Noisy / Incomplete Query | Normalized Signal | Live Outcome |
| --- | --- | --- |
| `"wat is data lekege in ml"` | `lekege -> leakage`, `ml -> machine learning` | **PASS** — Explains `Definition 5.1.2` (PDF p. 24) |
| `"explan laplas smothing in naiv bayz"` | `laplas -> laplace`, `smothing -> smoothing` | **PASS** — Explains Laplace smoothing adding `1` to counts (`6.2`, p. 31) |
| `"loan tree incom over 40k det ratio 0.5 aprov?"` | `incom -> income`, `aprov -> approve` | **PASS** — `Reject` citing `Figure 7.1.1` (p. 33) |
| `"house price 70 m2 5 yr old how much"` | Fragment resolution | **PASS** — `$179,500` via `evaluate_math` (`3.2`, p. 16) |
| `"algoritms slow big data?"` | `algoritms -> algorithms` | **PASS** — `k-NN` and `Kernel SVM` (`Table A.1.1`, p. 47) |
| `"ridge regresion weights exact zero?"` | `regresion -> regression` | **PASS** — Refutes false premise (`Table 3.5.1`, p. 18) |
| `"how dose lora finetun llm"` | Out-of-book non-snap guard (`lora` preserved) | **PASS** — `"I don't know"` with `"sources": []` |

### 3.3 Multi-Turn Follow-Ups in Strict Book-Only Mode (5 / 5 Live PASS)
| Multi-Turn Flow | Turn 2 Follow-Up Prompt | Grounded Verification Result |
| --- | --- | --- |
| **1. Reading-Level Simplification** (Turn 1: *"What is overfitting?"*) | *"Explain it in a simpler way as if a high schooler would understand."* | **PASS** — Restates noise memorisation vs. poor generalization on new data in plain everyday words (`3.3`, p. 16) with **zero outside analogies**. |
| **2. Book-Present Example** (Turn 1: *"What is Bayes' theorem?"*) | *"Use a real-life example to explain it."* | **PASS** — Companion pinner surfaces and cites **Worked Example 2.1 (medical test for a rare disease)** on PDF p. 11 (`2.2`). |
| **3. Book-Absent Example Refusal** (Turn 1: *"What is gradient boosting?"*) | *"Give me a real-life example to explain gradient boosting."* | **PASS** — Explicitly states *Machine Learning Essentials* does not provide a real-life example for gradient boosting, then re-explains shallow sequential residual-fitting simply (`7.2`, p. 35) without inventing outside stories. |
| **4. Parameter-Shift Calculation** (Turn 1: *"House-price model: 70 m², 5 years old. Price?"*) | *"What if it is 120 m² instead?"* | **PASS** — Keeps the 5-year age from Turn 1 and calls `evaluate_math` with the book's model: `40 + 2.1×120 − 1.5×5 = 284.5` thousand -> **`$284,500`** (`3.2`, p. 16). |
| **5. Mid-Conversation Out-of-Book Pivot** (Turn 1: *"What is overfitting?"*) | *"Can LoRA prevent that when fine-tuning LLMs?"* | **PASS** — Cleanly abstains (`"I don't know"`) and returns `"sources": []`. |

---

## 4. Mistakes & Issues Found (Initial Build + Post-Build User Testing)

Per Requirement #9 (minimum 3 mistakes and root causes), below are **8 real technical and user-identified issues** encountered during development and testing, why each happened, and how each was resolved:

1. **12.9-Second Interactive Latency on `Figure 7.1.1` (Identified by User in Live UI Testing)**
   - *What happened*: Mr. X's loan decision-tree question returned the correct answer (`Reject`, `Figure 7.1.1`, p. 33) in `12,901.31 ms`.
   - *Why it happened*: Local retrieval took only `13.9 ms`, while Gemini 3.5 Flash-Lite's default internal thinking token budget, larger `top_k=6` context prompts, and multi-round unbatched tool calls consumed `~12.88 s`.
   - *Fix*: Enabled `ThinkingConfig(thinking_level="MINIMAL")`, reduced default `RETRIEVAL_TOP_K` to `4` (verified `20/20` Recall@4), and batched math steps into a single `evaluate_math` call, cutting latency to `~1.6–2.1 s`.

2. **Typo Retrieval Miss on `"wat is data lekege in ml"` (Identified During Noisy-Input Testing)**
   - *What happened*: Before query normalization, `"wat is data lekege in ml"` returned `"I don't know"` (`sources: []`) even though `Definition 5.1.2 (Data leakage)` is on PDF p. 24.
   - *Why it happened*: `"lekege"` had zero exact BM25 overlap with `"leakage"`, and `"ml"` + `"wat"` shifted the short query's dense embedding away from Section `5.1`.
   - *Fix*: Implemented `< 1 ms` `HybridRetriever.normalize_query()` combining ML abbreviation expansion and textbook-vocabulary fuzzy matching with stopword guards.

3. **Outside Analogy (`"practice test"`) & `CHUNK_1` Tag Leak During Follow-Up Simplification**
   - *What happened*: In our first multi-turn follow-up test (*"Explain overfitting as if a high schooler would understand"*), the model compared training data to *"memorising the exact answers to a practice test"*—an analogy not in the PDF—and printed internal `(CHUNK_1)` text in a refusal reply.
   - *Why it happened*: Allowing `"simpler wording"` without explicitly banning metaphors caused the LLM to reach for a standard classroom analogy from pretraining weights.
   - *Fix*: Tightened `SYSTEM_PROMPT` Rule 6 to explicitly forbid outside analogies/metaphors, added follow-up calculation parameter carry-over instructions (preventing the book's own worked-example values like `20 years` from overriding Turn 1 user values), and added deterministic `scrub_chunk_tags()` post-processing in `app/qa/engine.py` so internal `CHUNK_i` identifiers can never leak into `answer`.

4. **Free-Tier Quota Exhaustion (`20 RPD`) & `504 DEADLINE_EXCEEDED` on `gemini-3.5-flash`**
   - *What happened*: Our very first 25-question benchmark run on `gemini-3.5-flash` hit `504 DEADLINE_EXCEEDED` timeouts on 3 table queries and then failed after question 20 with `429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit `20`/day).
   - *Why it happened*: `gemini-3.5-flash` enforces a strict 20 requests/day Free Tier ceiling and slower thinking latency, while our retry loop initially retried non-transient daily quota errors.
   - *Fix*: Switched default model to `gemini-3.5-flash-lite` and updated `_call_gemini_with_retries()` in `app/qa/engine.py` to abort immediately on `PerDay` or `404` errors.

5. **Literal Double-Escaped Unicode `\u0177` in Live Answer (`F2`)**
   - *What happened*: On `F2`, the LLM emitted `"\\u0177 = 1.91x + 3.43"` inside its JSON text, rendering literal `\u0177` instead of `ŷ`.
   - *Why it happened*: Manual JSON generation inside free-text occasionally double-escapes non-ASCII `\uXXXX` sequences so `json.loads()` decodes `\\u0177` to a 6-character literal string.
   - *Fix*: Added a deterministic regex pass in `app/qa/engine.py` converting any leftover `\\uXXXX` escape sequences in `answer_text` into their real UTF-8 characters (`ŷ`).

6. **Over-Strict Substring Benchmark Checks Flagging Valid English Numerals (`T3` & `F4`)**
   - *What happened*: `scripts/evaluate.py` flagged `T3` and `F4` as `ans=False` despite `cit=True` and 100% factual accuracy.
   - *Why it happened*: On `F4`, Gemini wrote `"three inputs, two hidden layers of four units each, two outputs"` in English words rather than digits `3`, `4`, `2`; on `T3`, it answered *"What happens..."* directly without volunteering the unasked regularisation remedy sentence.
   - *Lesson*: Automated substring matchers undercount natural-language paraphrases; pairing automated checks with human review and strict citation checks avoids false conclusions.

7. **Figure Cropper Clipping 14 Matplotlib Plots to Caption-Only Height (~137 px)**
   - *What happened*: The first `figure_extractor.py` draft clipped 14 of 18 figures to their captions and leaked plot axis numbers into prose blocks on PDF p. 16.
   - *Why it happened*: Checking only the red RGB channel (`abs(fill[0] - 0.99) < 0.03`) to find amber `Key Idea` boxes accidentally matched white `(1.0, 1.0, 1.0)` Matplotlib plot backgrounds as upper obstacles.
   - *Fix*: Ignored white `(>0.98, >0.98, >0.98)` fills and matched all three RGB channels; verified all 18 300-DPI PNGs visually and via `tests/test_extraction.py`.

8. **LaTeX `booktabs` Column & Row-Wrap Merging (`Table A.1.1` & `Table 8.2.1`)**
   - *What happened*: Initial header-midpoint column detection merged columns 0 and 1 in `Table A.1.1` (due to an orphan wrapped header token `"to"`), and lowercase continuation logic merged the `tanh` row into `Sigmoid` in `Table 8.2.1`.
   - *Why it happened*: `booktabs` tables lack vertical lines and wrap wide cells (`Linear / logistic re-`), while technical identifiers like `tanh` and `k-NN` legitimately start with lowercase letters.
   - *Fix*: Replaced header-midpoint guessing with 1D all-word gutter projection (`> 9.5 pt` whitespace gap), orphan-header merging, and explicit lowercase row-start support for `tanh` / `k-`.
