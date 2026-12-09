# Model Comparison and Selection

## 1. Evaluation Framework

The objective is to estimate customer fit rather than immediate purchase probability.

Historically won and disqualified leads are used as positive and negative evaluation groups, respectively. Lost deals are included in supervised training but excluded from the primary binary evaluation.

| Metric | Purpose |
|---|---|
| **TNR @ 90% TPR** | Maximize DQ rejection while retaining at least 90% of won leads |
| TNR @ 95% TPR | Evaluate a more conservative operating point |
| ROC-AUC | Measure overall ranking performance |
| MRR coverage | Measure retained historical revenue |
| Lead selection rate | Estimate potential prioritization workload |

Supervised models and weight optimization use stratified five-fold cross-validation (seed = 42), identical splits, and out-of-fold predictions. Preprocessing is fitted within each training fold.

Scores are clipped to 1–100 and rounded to integers.

The manual baseline is informed by full-dataset EDA and is therefore evaluated as an exploratory baseline rather than an independent held-out model.

## 2. Supervised Regression

### Target Definition

Customer fit is not directly observed. Historical outcomes are used to construct numerical proxy targets.

| Outcome | Target |
|---|---:|
| Disqualified | 1 |
| Lost | 20 / 40 / 60 |
| Won | 100 |

Different lost targets reflect uncertainty about the suitability of customers whose deals did not close.

MRR is reserved for evaluation rather than incorporated into the training target.

### Model Comparison

A total of 63 supervised configurations are evaluated.

| Model | Hyperparameter search |
|---|---|
| Linear Regression | Default |
| Ridge | α = 0.1, 1, 10, 100 |
| Lasso | α = 0.1, 0.5, 1, 5 |
| Decision Tree | Depth = 2–5; minimum leaf size = 10, 20, 30 |

Best configuration per model family and lost target, selected by TNR @ 90% TPR:

| Model | Lost target | AUC | TNR @ 90% TPR | TNR @ 95% TPR |
|---|---:|---:|---:|---:|
| **Manual Rules** | — | **0.9030** | **81.71%** | **66.46%** |
| Linear | 20 | 0.8419 | 68.90% | 48.78% |
| Linear | 40 | 0.8582 | 73.17% | 48.78% |
| Linear | 60 | 0.8668 | 71.95% | 49.39% |
| Ridge | 20 | 0.8692 | 72.56% | 46.95% |
| Ridge | 40 | 0.8583 | 73.78% | 49.39% |
| Ridge | 60 | 0.8713 | 71.95% | 50.00% |
| Lasso | 20 | 0.8478 | 68.29% | 46.34% |
| Lasso | 40 | 0.8639 | 73.17% | 47.56% |
| Lasso | 60 | 0.8813 | 74.39% | 43.29% |
| Tree | 20 | 0.7788 | 58.54% | 37.80% |
| Tree | 40 | 0.7748 | 60.37% | 26.22% |
| Tree | 60 | 0.8237 | 65.24% | 29.88% |

Intermediate and higher lost targets generally perform better. However, none of the supervised configurations exceeds the manual baseline on the primary metric.

## 3. Feature Ablation and Learned Rule Weights

Two alternative feature representations are investigated to reduce feature noise and preserve domain knowledge.

| Representation | Description |
|---|---|
| Full | Eight structured and derived features |
| Selected | Five features used by the manual rules |
| Rule-derived | Five normalized rule components with learned weights |

Rule-derived models are also evaluated with non-negative coefficients and with or without the Non-PRO score cap.

| Representation | Best model | Lost target | AUC | TNR@90 | TNR@95 |
|---|---|---:|---:|---:|---:|
| **Manual Rules** | Rules | — | **.9030** | **81.71%** | **66.46%** |
| Full | Lasso | 60 | .8813 | 74.39% | 43.29% |
| Selected | Ridge | 40 | .8746 | 76.22% | 51.22% |
| Rule-derived | Lasso | 20 | .8865 | 76.83% | 62.80% |
| Rule-derived + cap | Lasso | 20 | .8867 | 76.83% | 62.80% |

Removing weaker features and using domain-informed representations improve the best observed supervised performance, but the manual baseline remains ahead.

## 4. Direct Weight Optimization

Regression minimizes prediction error rather than the primary business metric. Therefore, rule weights are also optimized directly for TNR @ 90% TPR.

Constraints:

- Non-negative weights summing to 100.
- Five-point increments.
- Existing Non-PRO score cap retained.

Two search spaces are evaluated: 10,626 unrestricted combinations and 1,032 combinations with additional business constraints.

Weights are optimized within each training fold and applied to the corresponding validation fold.

| Approach | Evaluation | AUC | TNR@90 | TNR@95 |
|---|---|---:|---:|---:|
| Manual Rules | Exploratory | .9030 | 81.71% | 66.46% |
| Unrestricted | OOF | .9049 | 73.17% | 70.12% |
| Constrained | OOF | .9005 | 74.39% | 65.85% |
| Unrestricted | In-sample | .9109 | 85.37% | 67.68% |
| Constrained | In-sample | .9053 | 84.15% | 70.73% |

### Weight Analysis

| Component | Manual | Unrestricted CV mean | Constrained CV mean |
|---|---:|---:|---:|
| Need category | 35 | 26 | 29 |
| Job title | 25 | 20 | 20 |
| Email domain | 15 | 34 | 27 |
| Company size | 15 | 16 | 21 |
| Contacts | 10 | 4 | 3 |

Direct optimization improves in-sample performance but achieves lower primary-metric performance on out-of-fold predictions.

Optimized weights also favor email domain over contact volume. This may undervalue contact volume as an indicator of potential contract value.

## 5. Final Model Selection

| Approach | AUC | TNR@90 | TNR@95 | MRR coverage@90 |
|---|---:|---:|---:|---:|
| **Manual Rules** | .9030 | **81.71%** | 66.46% | **89.23%** |
| Full — Lasso | .8813 | 74.39% | 43.29% | 82.74% |
| Selected — Ridge | .8746 | 76.22% | 51.22% | 88.36% |
| Rule-derived — Lasso + cap | .8867 | 76.83% | 62.80% | 87.91% |
| Optimized — Unrestricted | **.9049** | 73.17% | **70.12%** | 87.91% |
| Optimized — Constrained | .9005 | 74.39% | 65.85% | 88.25% |

The manually weighted model (`rules_v1`) is retained based on:

- Strongest observed performance on the primary metric.
- Alignment with customer fit and revenue potential.
- Deterministic, interpretable scoring.
- Low inference latency and minimal operational complexity.

The experiments provide insufficient evidence to justify a more complex model. They do not establish that manual rules generalize better to unseen data.

## 6. Threshold Selection

| ROC curve | Threshold sensitivity |
|---|---|
| ![](assets/evaluation/roc_curve.png) | ![](assets/evaluation/threshold_sensitivity.png) |

![Score distribution by outcome](assets/evaluation/score_distribution.png)

Three operating points are evaluated under different minimum won-recall constraints.

| Metric | Threshold 65 | **Threshold 58** | Threshold 55 |
|---|---:|---:|---:|
| Target recall | 90% | 95% | 100% |
| Actual won recall | 93.10% | **98.28%** | 100% |
| Won retained | 54/58 | **57/58** | 58/58 |
| DQ rejection | 81.71% | **66.46%** | 62.20% |
| DQ rejected | 134 | **109** | 102 |
| Lost retained | 55 | **59** | 62 |
| Leads prioritized | 139 | **171** | 182 |
| Leads below threshold | 161 | **129** | 118 |
| MRR coverage | 89.23% | **99.22%** | 100% |
| Missed MRR | €1,237 | **€90** | €0 |

**Recommended threshold: 58/100.**

Lowering the threshold from 65 to 58 prioritizes 32 additional leads and retains €1,147 in additional historical MRR. Further lowering it to 55 prioritizes 11 additional leads for only €90 in additional MRR.

Threshold 58 therefore represents a reasonable initial trade-off, retaining 98.28% of won leads and 99.22% of observed MRR while placing 43% of all leads below the priority threshold.

This is a prioritization recommendation, not an automatic qualification rule. Existing routing remains unchanged in shadow mode.

### Error Analysis

The only missed won lead at threshold 58 scores 55 and generates €90 in MRR.

Its inquiry describes exploratory marketing automation needs, and its company size is missing. Both contribute to the lower score.

This highlights potential limitations in distinguishing exploratory language from underlying customer fit and handling incomplete information.

No rules are changed to accommodate this individual example.

## 7. Limitations

- Small synthetic dataset.
- Manual feature engineering and rules informed by full-dataset EDA.
- Hyperparameter selection and evaluation use the same OOF predictions.
- Threshold selection uses the historical evaluation dataset.
- Historical disqualification is an imperfect proxy for customer fit.
- Realized MRR is observed only for won deals.

All reported metrics should therefore be interpreted as exploratory historical backtesting. Prospective shadow-mode validation is required before influencing actual routing decisions.

## 8. Reproducibility

Run from the repository root:

```
python -m src.train
python -m src.ablation
python -m src.optimize_weights
python -m src.threshold_analysis
```

Experiment results, predictions, weights, and evaluation figures are saved under `outputs/`.