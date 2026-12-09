# 🚀 Explainable AI Lead Scoring for Brevo

A privacy-aware lead scoring system for PRO sales prioritization, combining interpretable scoring rules with local AI inference.

Designed to operate in shadow mode without changing existing lead qualification or routing.

## 📊 Key Results
<img src="docs/assets/key_results.svg" alt="Key Results" width="100%">

<sub>Retrospective evaluation on 300 leads. Selected threshold: 58, retaining 98.28% of historical won leads. API latency measured on 50 sequential synthetic requests.</sub>

## 🏗️ System Architecture

The lead scoring system shares one scoring engine across API serving, batch scoring, and CRM synchronization.

It combines deterministic scoring for structured business signals with local LLM-based classification for ambiguous free-text inquiries, while applying best-effort PII redaction before local inference.

<img src="docs/assets/architecture.svg" alt="Lead scoring system architecture" width="100%">

<sub>Shared architecture for batch scoring, API inference, local persistence, and Brevo CRM synchronization.</sub>

## 🎯 Scoring Model

The fit score measures how closely a lead resembles historical buying customers. Five interpretable scoring components were selected through exploratory data analysis and model comparison.

```math
\begin{aligned}
S_{\mathrm{raw}} = {}&
35f_{\mathrm{customer\ needs}} 
&+ 25f_{\mathrm{job\ title}} 
&+ 15f_{\mathrm{email\ domain\ type}} 
&+ 15f_{\mathrm{company\ size}} 
&+ 10f_{\mathrm{contacts\ in\ account}}
\end{aligned}
```

| Component           | What it evaluates                                      |
| ------------------- | ------------------------------------------------------ |
| Customer needs      | Business requirements expressed in the inquiry         |
| Job title           | Professional role of the person submitting the inquiry |
| Email domain type   | Corporate vs. free email domain                        |
| Company size        | Number of employees                                    |
| Contacts in account | Existing contact count in the Brevo account            |

Each scoring function maps its input to a value between 0 and 1 using deterministic, data-informed rules. The final score is bounded between 1 and 100, with a cap of 10 for non-PRO inquiries.

## 💡 Design Principles

### 🔍 Explainable

Each scoring component reflects interpretable customer characteristics and historically observed patterns. The contribution of each feature is deterministic and auditable. 
The API returns a human-readable rationale generated directly from the scoring components.

**Example API response:**

```json
{
  "score": 95,
  "rationale": "High fit based on a concrete migration need, a corporate email domain, and a company size of 51-200.",
  "score_version": "hybrid_v2"
}
```

### 🛡️ Robust

A rule-first classifier with a local LLM fallback handles multilingual, misspelled, and unfamiliar customer inquiries.
If semantic inference fails, the system retains the Unknown category and continues scoring.

### 🔒 Privacy-aware

Only free-text inquiries are passed to the LLM after best-effort PII redaction using regex, known entity matching, and multilingual NER. Both NER and LLM inference run locally, without sending customer data to external inference services.

## 📈 Evaluation

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/evaluation/score_distribution.png" alt="Historical score distribution" width="100%">
      <br>
      <sub>Score distribution by historical outcome</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/evaluation/prioritization_matrix.png" alt="Lead prioritization matrix" width="100%">
      <br>
      <sub>Lead prioritization at threshold 58</sub>
    </td>
  </tr>
</table>

See the detailed evaluation reports for methodology, model selection, threshold analysis, and limitations.

## 🎬 Demo

[![Watch Demo](https://img.shields.io/badge/▶_Watch_Demo-2%3A40-008F65?style=for-the-badge)](https://drive.google.com/file/d/1Jqtv8Sw8QWT1pUqYOSLxpjeKVt3Du5Zx/view?usp=sharing)

Live scoring, explainable API responses, and Brevo CRM synchronization.

## ⚡ Quick Start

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

Interactive API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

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

## 📚 Documentation

| Document                                     | Contents                                            |
| -------------------------------------------- | --------------------------------------------------- |
| [Architecture](docs/architecture.md)         | System design, data flow and CRM integration        |
| [Data Exploration](docs/data_exploration.md) | Feature selection and historical patterns           |
| [Model Comparison](docs/model_comparison.md) | Model selection, backtesting and threshold analysis |
| [LLM vs. Rules](docs/llm_vs_rules.md)        | Robustness, privacy–utility trade-off and latency   |

## 🔎 Limitations

Historical and synthetic benchmark results are exploratory. Redaction is best-effort rather than guaranteed anonymization. Production deployment requires further validation, concurrency testing, data governance, and model license verification.

## 🤖 AI-Assisted Development

ChatGPT was used throughout development to assist with implementation, debugging, experimental design, and documentation.
I brought the original design and directions, reviewed the generated code, executed and validated the experiments, and made the final architectural and scoring decisions.
