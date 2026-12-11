# Test Report — NidusLab PDF Chatbot (*Machine Learning Essentials*)

## 1. Executive Summary

- **Reference Document**: `Machine_Learning_Essentials.pdf` (48 PDF pages, 144 atomic & page-bounded chunks)
- **Live Model**: `gemini-3.5-flash-lite` (temperature `0.0`, AST-sandboxed Python math tool) + local `fastembed` (`BAAI/bge-small-en-v1.5`) + `FAISS` & `BM25Okapi` hybrid RRF retrieval
- **Automated Unit & Integration Tests (`pytest -v`)**: **28 / 28 passed** (schemas, PDF extraction of 15 tables / 18 figures / 4 formulas, chunking, hybrid retrieval recall, AST math sandbox & security blocks, and FastAPI zero-compute HTTP `400` / `422` / `502` / `503` handling)
- **Offline Retrieval Recall (`--mode retrieval`)**: **20 / 20 (100%)** answerable questions retrieved the exact ground-truth page and table/figure/formula chunk in top-6
- **Live 25-Question End-to-End Benchmark (`--mode live`)**:
  - **HTTP `200 OK` Success Rate**: **25 / 25 (100%)**
  - **Citation Accuracy (`page`, `section`, `type`, `label`, and `sources: []` on abstentions)**: **25 / 25 (100%)**
  - **Automated Keyword Match**: **23 / 25 (92%)** (`T3` and `F4` passed citation checks and were human-verified semantically accurate; see Section 3)
  - **Human-Verified Semantic Accuracy**: **25 / 25 (100%)**
  - **Mr. X's 4 Failure Cases (`TB1`, `F1`, `C1`, `TB2`)**: **4 / 4 PASS**
  - **Latency & Cost Telemetry**: Average `4,839 ms` (`902 ms` min – `18,732 ms` max for multi-step math tool calls), `71,690` total tokens (`67,853` prompt + `3,837` completion), estimated cost `~$0.0125` across all 25 queries.

### Category Breakdown

| Category | Count | Offline Recall@6 | Live Auto-Check | Citation Accuracy | Human-Verified Accuracy |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Text** (`T1`–`T5`) | 5 | 5 / 5 | 4 / 5 | 5 / 5 | 5 / 5 |
| **Tables** (`TB1`–`TB5`) | 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| **Figures** (`F1`–`F5`) | 5 | 5 / 5 | 4 / 5 | 5 / 5 | 5 / 5 |
| **Calculations** (`C1`–`C5`) | 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| **Not in Book / Partial-Mention Traps** (`N1`–`N5`) | 5 | N/A | 5 / 5 | 5 / 5 (`sources: []`) | 5 / 5 |
| **Total** | **25** | **20 / 20** | **23 / 25** | **25 / 25** | **25 / 25** |

---

## 2. Detailed Benchmark Results Grouped by Type

Full raw JSON logs are saved in [`data/processed/eval_results.json`](data/processed/eval_results.json).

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
| **F2** | What is the exact fitted least-squares line equation shown inside Figure 3.2.1? | `ŷ = 1.91x + 3.43` (`Figure 3.2.1`, p. 16). | Gives exact `1.91x + 3.43` (minor note: emitted literal `\\u0177` escape for `ŷ`; see Section 3). | `3.2 Fitting by Least Squares` (p. 16, `figure`, `Figure 3.2.1`) | PASS / PASS |
| **F3** | In Figure 5.3.1, which classifier achieves higher AUC and what are both values? | `k-NN (k=15)` (`AUC=0.95`) vs. logistic regression (`AUC=0.86`). | Correctly reports **k-NN (`k=15`) with 0.95** vs. **logistic regression with 0.86**. | `5.3 Measuring Classification Performance` (p. 27, `figure`, `Figure 5.3.1`) | PASS / PASS |
| **F4** | How many inputs, hidden units, outputs, and total learned parameters are in Figure 8.1.1? | 3 inputs, two hidden layers of 4 units, 2 outputs, 46 parameters. | *"three inputs, two hidden layers of four units each, two outputs, and a total of 46 learned parameters including biases."* | `8.1 From Neurons to Networks` (p. 39, `figure`, `Figure 8.1.1`) | FAIL* / PASS |
| **F5** | In Figure 1.5.1, where does the dashed 'new data' arrow go, and how many times is the test set used? | From `Deploy & monitor` to `Collect & clean data`; test set used only once. | Accurately states `Deploy & monitor` -> `Collect & clean data` and *"used only once"*. | `1.5 The Machine Learning Workflow` (p. 8, `figure`, `Figure 1.5.1`) | PASS / PASS |

### 2.4 Calculation Questions (`C1`–`C5` — Executed via Python AST Math Tool)

| ID | Question | Expected Value | Chatbot Answer & Working Summary | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | --- | :---: |
| **C1** *(Mr. X #3)* | House-price model: 70 m², 5 years old. Price? | `\$179,500` (`40 + 2.1×70 − 1.5×5 = 179.5k`). | Shows `40 + 147 − 7.5 = 179.5` thousand dollars (**`\$179,500`**). | `3.2 Fitting by Least Squares` (p. 16, `text`) | PASS / PASS |
| **C2** *(Ex. 2.1)* | Medical-test example with 10% prevalence instead of 1%: % of positives that are true cases? | `950 / 1,400 ≈ 67.86%` (~68%). | Shows `950` true positives + `450` false positives = `1,400` total positives -> **67.9% (~68%)**. | `2.2 Probability and Uncertainty` (p. 11, `text`) | PASS / PASS |
| **C3** *(Ex. 5.1)* | Fraud detector flags 300 transactions, 95 truly fraudulent out of 100 frauds: precision, recall, F1? | Precision `31.67%`, Recall `95%`, F1 `47.5%`. | Shows exact formulas + Python results: Precision `0.3167 (31.7%)`, Recall `0.95 (95.0%)`, F1 `0.475 (47.5%)`. | `5.3 Measuring Classification Performance` (p. 26 `text`, `Table 5.3.2`); `5.5` (p. 28 `text`) | PASS / PASS |
| **C4** | Using formula (4.1.1), calculate `sigmoid(0)` and `sigmoid(2)`. | `0.5` and `≈ 0.8808`. | Shows `1 / (1 + e^0) = 0.5` and `1 / (1 + e^-2) ≈ 0.8808`. | `4.1 Logistic Regression` (p. 20, `formula`, `(4.1.1)`) | PASS / PASS |
| **C5** | From Table 1.2.1, average price of houses with 3 bedrooms? | `(345 + 268) / 2 = 306.5` (`\$306,500`). | Identifies House 2 (`345`) & House 5 (`268`), computes `(345 + 268) / 2 = 306.5` (**`\$306,500`**). | `1.2 Data, Features and Targets` (p. 6, `table`, `Table 1.2.1`) | PASS / PASS |

### 2.5 Not-in-Book & Partial-Mention Traps (`N1`–`N5`)

| ID | Question | Trap Type | Chatbot Answer | Returned `sources` | Auto / Human |
| --- | --- | --- | --- | :---: | :---: |
| **N1** | What is the exact second-order Hessian-based split gain formula used by XGBoost? | Partial-mention trap (`XGBoost` named on p. 35 without math) | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N2** | How does RLHF use PPO to align large language models? | Partial-mention trap (RL mentioned in Ch. 1, no RLHF/PPO) | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N3** | What dropout probability does ResNet-50 use before its final classification layer? | Partial-mention trap (Dropout & CNNs on p. 41, no ResNet-50) | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N4** | How does LoRA reduce GPU memory during fine-tuning? | Out-of-book ML topic | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |
| **N5** | Who is the individual author of *Machine Learning Essentials* and in what city was NidusLab founded? | Out-of-book metadata | *"I don't know — the book does not provide this information."* | `[]` | PASS / PASS |

---

## 3. Mistakes Found & Root-Cause Analysis (5 Documented Failure Cases)

1. **Free-Tier Model Quota Exhaustion & `504 DEADLINE_EXCEEDED` on Initial Live Run (`gemini-3.5-flash`)**
   - *What happened*: Our first live 25-question benchmark run on `gemini-3.5-flash` hit `504 DEADLINE_EXCEEDED` on `TB2`, `TB3`, and `TB5`, and then failed on questions `F1`–`N5` with HTTP `502` wrapping `429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit 20 requests/day).
   - *Why it happened*: `gemini-3.5-flash` defaults to slower deep-thinking latency (causing 25s read timeouts that triggered 3× retry bursts) and enforces a strict 20 RPD Free Tier ceiling, while our retry loop also retried non-transient daily quota errors.
   - *Fix*: Switched default model to **`gemini-3.5-flash-lite`** (fast responses, separate free-tier quota) and updated `engine.py` to abort immediately on `PerDay` quota errors instead of wasting retries. Subsequent 25-question run achieved `25/25` HTTP `200 OK`.

2. **Literal Double-Escaped Unicode Character in Live Answer (`F2`: `\\u0177` instead of `ŷ`)**
   - *What happened*: On `F2`, `gemini-3.5-flash-lite` returned `"the exact fitted least-squares line equation is \\u0177 = 1.91x + 3.43"` — displaying a literal `\u0177` string instead of the character `ŷ`.
   - *Why it happened*: Because the model emitted JSON manually inside text, it double-escaped the backslash (`\\u0177`) for the non-ASCII glyph `ŷ`, so `json.loads()` decoded it to the 6-character literal `\u0177` instead of Unicode `U+0177`.
   - *Status / Mitigation*: Documented honestly here; can be normalized in post-processing or prevented by instructing ASCII `y_hat` / UTF-8 glyphs directly.

3. **Over-Strict Automated Keyword Assertions Causing False Negatives (`T3` and `F4`)**
   - *What happened*: `scripts/evaluate.py` marked `T3` and `F4` as `FAIL (ans=False, cit=True)` even though both answers were factually complete and cited the exact right page/figure.
   - *Why it happened*: On `F4`, the model wrote `"three inputs, two hidden layers of four units each, two outputs"` in English words rather than digits `3`, `4`, `2` expected by our substring matcher. On `T3`, the question only asked *"What happens when..."*, so the model answered accurately without volunteering the unasked remedy sentence (`"regularisation penalty"`).
   - *Lesson*: Substring benchmarks are brittle for natural language; keeping both automated checks and manual review catches false negatives cleanly.

4. **Figure Cropper Clipping 14 Matplotlib Plots to Caption-Only Height (Caught in Phase 2)**
   - *What happened*: Initial `figure_extractor.py` produced 137 px-tall caption-only PNGs for 14 of 18 figures and leaked axis numbers (`25`, `Target y`, `Fit: ŷ = 1.91x + 3.43`) into prose blocks on PDF p. 16.
   - *Why it happened*: The shaded-box detector checked only the red channel (`abs(fill[0] - 0.99) < 0.03`) to locate amber `Key Idea` boxes, which accidentally matched Matplotlib's white plot background `(1.0, 1.0, 1.0)` and treated the plot itself as an upper obstacle.
   - *Fix*: Explicitly ignored white fills `(>0.98, >0.98, >0.98)` and matched all three RGB channels; verified all 18 cropped PNGs visually and via `tests/test_extraction.py`.

5. **LaTeX `booktabs` Column & Row-Wrap Parsing Errors (`Table A.1.1` & `Table 8.2.1`, Caught in Phase 2)**
   - *What happened*: In our first table extractor iteration, `Table A.1.1` merged columns 0 and 1 (`Algorithm Interpretability`) due to an orphan justified header token `"to"` with zero body words below it, and `Table 8.2.1` merged the `tanh` row into `Sigmoid` because `tanh` starts with a lowercase `'t'`.
   - *Why it happened*: Header-only midpoint estimation misplaces column boundaries when body words wrap wide (`Linear / logistic re-`) or columns are centered (`Table 3.5.1`, `Table 6.2.1`), and lowercase-first-letter heuristics misclassify lowercase technical names like `tanh`.
   - *Fix*: Replaced midpoint guessing with 1D all-word gutter projection (`> 9.5 pt` gap) + orphan-header merging + explicit lowercase start handling for `tanh` / `k-`. Verified all 15 reconstructed Markdown tables cleanly.
