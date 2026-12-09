# LLM vs. Rule-Based Classification

## 1. Design Decision

**Selected approach: rule-based fit scoring with a local LLM fallback for unknown customer inquiries (Strict Hybrid).**

The historical dataset contains 300 leads but only 79 unique non-empty inquiries and approximately 16 underlying text templates. Consequently, historical backtesting alone cannot establish robustness to diverse customer language.

A separate synthetic benchmark of 50 inquiries was constructed:

| Inquiry type | N |
|---|---:|
| Typographical errors | 10 |
| French / Japanese | 10 |
| Paraphrased inquiries | 10 |
| Novel realistic inquiries | 10 |
| Mixed or complex intent | 10 |

Each inquiry has a manually specified reference category and a reference score calculated using the existing scoring rules.

## 2. Classifier Comparison

Qwen2.5-Instruct is evaluated using zero-shot, constrained next-token classification, without fine-tuning.

- **Rules:** deterministic regex classification.
- **LLM:** semantic classification of all non-empty inquiries.
- **Broad Hybrid:** LLM fallback for Unknown and General exploration.
- **Strict Hybrid:** LLM fallback for Unknown only.

![Historical performance vs. robustness](assets/robustness/historical_vs_robustness.png)

| Metric | Rules | Strict Hybrid | Broad Hybrid | LLM 3B |
|---|---:|---:|---:|---:|
| **Historical evaluation (N = 300)** | | | | |
| ROC-AUC | **0.9030** | **0.9030** | 0.8707 | 0.8378 |
| TNR @ 90% TPR | **81.71%** | **81.71%** | 75.00% | 59.15% |
| Won recall @ 58 | **98.28%** | **98.28%** | 94.83% | 89.66% |
| MRR coverage @ 58 | **99.22%** | **99.22%** | 98.54% | 95.61% |
| **Robustness evaluation (N = 50)** | | | | |
| Category accuracy | 14% | 86% | 90% | **94%** |
| Score MAE | 17.42 | 4.18 | 3.58 | **2.08** |
| Threshold errors | 14 | 3 | 2 | **1** |

![Threshold errors](assets/robustness/threshold_errors.png)

The initial 0.5B model achieved only 20% category accuracy, compared with 94% for the 3B model.

While the 3B model improves semantic classification, replacing all existing rules reduces historical discrimination. Strict Hybrid preserves all 300 historical scores while reducing robustness score error by 75.9% and threshold errors by 78.6%.

## 3. Scoring Sensitivity

Some customer inquiries span multiple categories. Large differences between category points can therefore amplify classification errors.

Four scoring schemes were evaluated with each classifier.

| Need category | Original | Mild | Moderate | Strong |
|---|---:|---:|---:|---:|
| Migration | 35 | 35 | 35 | 35 |
| Advanced | 32 | 32 | 33 | 33 |
| Early-stage | 15 | 20 | 25 | 28 |
| General | 8 | 15 | 20 | 25 |
| Unknown | 5 | 5 | 5 | 5 |
| Non-PRO | 0 | 0 | 0 | 0 |

Results for Strict Hybrid:

| Metric | Original | Mild | Moderate | Strong |
|---|---:|---:|---:|---:|
| Historical AUC | .9030 | .9062 | .9036 | .8998 |
| Historical TNR@90 | **81.71%** | 80.49% | 76.83% | 74.39% |
| Score MAE | **4.18** | 4.60 | 4.90 | 5.20 |
| Threshold errors | **3** | **3** | 4 | 4 |

Increasing the points of lower-scoring commercial categories does not improve downstream robustness. It increases the gap between commercial and Unknown or Non-PRO classifications.

The original points are retained.

## 4. Privacy–Utility Trade-off

Only `need_free_text` is passed to the LLM, following:

- Pattern-based redaction of email addresses, phone numbers, and URLs.
- Matching and masking of known company names.
- Local multilingual NER using `urchade/gliner_multi_pii-v1`.

Both NER and LLM inference run locally.

![Privacy-utility trade-off](assets/robustness/privacy_utility.png)

| NER configuration | Score MAE | Threshold errors |
|---|---:|---:|
| Without NER | 4.18 | 3 |
| Threshold 0.4 | 7.68 | 6 |
| Threshold 0.9 | 4.18 | 3 |

At threshold 0.4, NER incorrectly masks business-relevant phrases, particularly in Japanese, causing downstream classification errors.

Increasing the threshold to 0.9 restores scoring performance on the benchmark.

The final redaction smoke test successfully masks sensitive or identifying content in 9/10 examples and preserves 6/6 non-sensitive inquiries. One Japanese personal name remains undetected.

Redaction is therefore a best-effort data minimization mechanism, not guaranteed anonymization.

## 5. Final API Performance

The integrated system was evaluated through 50 sequential HTTP requests, including input validation, redaction, LLM inference, scoring, rationale generation, and SQLite persistence.

| Execution path | N | P50 | P95 | Maximum |
|---|---:|---:|---:|---:|
| Rules | 11 | 12 ms | 13 ms | 13 ms |
| NER + LLM | 39 | 204 ms | 242 ms | 245 ms |
| **Overall** | **50** | **196 ms** | **234 ms** | **245 ms** |

- Requests completed within 2 seconds: **50/50**
- Inference failure fallbacks: **0**
- Historical scores preserved after integration: **300/300**
- Final robustness score MAE: **4.18**
- Final threshold errors: **3/50**

## 6. Limitations

The robustness benchmark is synthetic and informs model selection and NER threshold adjustment. Results are exploratory, rather than independent estimates of production performance.

Category ambiguity, undetected personal information, and the large impact of the Non-PRO score cap remain limitations.

Latency measurements exclude model startup and concurrent request workloads. Commercial deployment also requires verification of model licensing and infrastructure requirements.