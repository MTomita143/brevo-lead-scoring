# Explainable AI Lead Scoring for Brevo

A privacy-aware lead scoring system for PRO sales prioritization, combining interpretable scoring rules with local AI inference.

Designed to operate in shadow mode without changing existing lead qualification or routing.

## Key Results

<table width="100%">
  <tr>
    <td width="50%">
      <sub>Historical ROC-AUC</sub>
      <h2>0.903</h2>
    </td>
    <td width="50%">
      <sub>Disqualified lead rejection</sub>
      <h2>66.46%</h2>
    </td>
  </tr>
  <tr>
    <td>
      <sub>Won lead recall</sub>
      <h2>98.28%</h2>
    </td>
    <td>
      <sub>Historical MRR coverage</sub>
      <h2>99.22%</h2>
    </td>
  </tr>
  <tr>
    <td>
      <sub>Robustness score error reduction</sub>
      <h2>75.9%</h2>
    </td>
    <td>
      <sub>P95 API latency</sub>
      <h2>234 ms</h2>
    </td>
  </tr>
</table>

<sub>Retrospective evaluation on 300 leads (ROC-AUC: Won vs. Disqualified; operating threshold: 58). Robustness and sequential API latency evaluated on 50 synthetic inquiries.</sub>

## Design Principles

### Explainable

Data-driven feature selection and interpretable customer need categories form the basis of a deterministic scoring model. Every score is accompanied by a human-readable rationale.

```json
{
  "score": 95,
  "rationale": "High fit based on a concrete migration need, a corporate email domain, and a company size of 51-200.",
  "score_version": "hybrid_v2"
}
```

### Robust

A rule-first classifier with a local LLM fallback improves robustness to multilingual, misspelled, and previously unseen customer inquiries while preserving historical scoring performance.

If semantic inference fails, the system retains the Unknown category and continues scoring.

### Privacy-aware

Only free-text inquiries are passed to the LLM after best-effort PII redaction using regex, known entity matching, and multilingual NER.

Both NER and LLM inference run locally, without sending customer data to external inference services.

## Evaluation

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/evaluation/score_distribution.png" alt="Historical Score Distribution">
    </td>
    <td width="50%">
      <img src="docs/assets/robustness/historical_vs_robustness.png" alt="Historical performance vs. text robustness">
    </td>
  </tr>
</table>

See the detailed evaluation reports below for methodology, model selection, threshold analysis, and limitations.

## Demo

<!-- Add demo video link here. -->

## Quick Start

**1. Install dependencies**

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

For the final Hybrid model:

```bash
uv pip install -r requirements-hybrid.txt
```

Hybrid mode downloads pretrained models on first execution. A GPU is recommended. Rules-only mode requires no local inference models.

**2. Launch the API**

```bash
SCORING_MODE=hybrid \
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: http://127.0.0.1:8000/docs

Use `SCORING_MODE=rules` for lightweight execution.

**3. Run historical batch scoring**

Place the provided dataset at `data/data.csv`.

```bash
SCORING_MODE=hybrid python -m src.batch
```

**4. Synchronize with Brevo CRM**

Create a Brevo pipeline with Won and Lost stages.

```bash
cp .env.example .env
```

Configure `BREVO_API_KEY` and `BREVO_PIPELINE_NAME` in `.env`, then run:

```bash
python -m src.crm setup
python -m src.crm seed
python -m src.crm sync
```

Scores are persisted in SQLite and synchronized only to leads with associated CRM deals. Repeated runs avoid duplicate deal creation and unnecessary updates.

**5. Run tests**

```bash
python -m pytest -q
```

**6. Evaluate robustness and API latency**

With the Hybrid API running:

    python -m src.benchmark_api

The [synthetic benchmark](benchmarks/text_robustness.csv) contains 50 manually constructed and annotated inquiries inspired by the customer need categories identified during historical data exploration. It evaluates sensitivity to typos, multilingual inputs, paraphrases, novel requirements, and mixed intent.

The benchmark does not contain original customer records and is intended as a targeted robustness stress test rather than an independent estimate of production performance.

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | System design, data flow, CRM integration |
| [Data Exploration](docs/data_exploration.md) | Feature selection and historical patterns |
| [Model Comparison](docs/model_comparison.md) | Model selection, backtesting and threshold analysis |
| [LLM vs. Rules](docs/llm_vs_rules.md) | Robustness, privacy–utility trade-off and latency |

## Limitations

Historical and synthetic benchmark results are exploratory. Redaction is best-effort rather than guaranteed anonymization. Production deployment requires further validation, concurrency testing, data governance, and model license verification.
