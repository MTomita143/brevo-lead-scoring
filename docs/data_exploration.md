# Exploratory Data Analysis

The objective is to identify features associated with customer fit and revenue potential to inform the scoring model.

Full analysis: [Exploration notebook](../notebooks/01_exploration.ipynb).

## 1. Dataset Overview

| Outcome | Leads | Proportion |
|---|---:|---:|
| Disqualified | 164 | 54.7% |
| Lost | 78 | 26.0% |
| Won | 58 | 19.3% |
| **Total** | **300** | **100%** |

**Key findings**

- Industry has substantial missingness (47.7%).
- Among 195 distinct company names, 80 are repeated. Repeated names frequently have inconsistent countries and company sizes, suggesting synthetic data artifacts.
- Each lead is therefore treated independently, and company name is excluded from scoring.
- Outcome, deal ID, and realized MRR are excluded from model inputs to prevent target leakage.

## 2. Structured Features

| Job title | Email domain |
|---|---|
| ![](assets/eda/cat_job_title.png) | ![](assets/eda/cat_email_domain_type.png) |

| Company size | Industry |
|---|---|
| ![](assets/eda/cat_company_size.png) | ![](assets/eda/cat_industry.png) |

![Outcome by country](assets/eda/cat_country.png)

**Key findings**

- Job title and email domain provide strong separation between historical outcomes.
- Medium-sized companies (51–1,000 employees) show favorable outcome distributions.
- Industry and country show some variation, but limited subgroup sizes and missingness reduce confidence in their predictive relevance.

## 3. Free-Text Analysis

A priority-ordered regex classifier transforms free-text inquiries into six interpretable categories.

| Need category | Count |
|---|---:|
| Migration / Switching | 69 |
| Advanced business needs | 53 |
| Early-stage adoption | 54 |
| General exploration | 83 |
| Non-PRO inquiry | 27 |
| Unknown / Other | 14 |

![Outcome by need category](assets/eda/cat_need_category.png)

**Key findings**

- Migration and advanced business requirements are associated with more favorable outcomes.
- Non-PRO inquiries are predominantly disqualified.
- All 286 substantive inquiries receive a meaningful category. The remaining 14 are missing values or test messages.

This supports deterministic text categorization for the provided dataset, although generalization to more diverse production inquiries remains unverified.

## 4. Revenue Potential

![MRR distribution](assets/eda/mrr_distribution.png)

The 58 won deals represent €11,485 in total MRR, with a median of €106.50. The distribution is right-skewed.

### Numerical Features

| Contacts in account | Current monthly spend |
|---|---|
| ![](assets/eda/mrr_contacts_in_account.png) | ![](assets/eda/mrr_current_monthly_spend_eur.png) |

| Feature | Spearman correlation with MRR |
|---|---:|
| Contacts in account | 0.788 |
| Current monthly spend | 0.046 |

Contact volume is strongly associated with realized contract value, despite its relatively weak separation between historical outcomes.

### Categorical Features

| Company size | Industry |
|---|---|
| ![](assets/eda/mrr_company_size.png) | ![](assets/eda/mrr_industry.png) |

| Job title | Email domain |
|---|---|
| ![](assets/eda/mrr_job_title.png) | ![](assets/eda/mrr_email_domain_type.png) |

| Country | Need category |
|---|---|
| ![](assets/eda/mrr_country.png) | ![](assets/eda/mrr_need_category.png) |

Revenue patterns across categorical features are interpreted cautiously due to the limited number of won deals.

## 5. Implications for Scoring

Five features are selected for the initial rule-based model.

| Feature | Maximum points | Rationale |
|---|---:|---|
| Need category | 35 | Alignment with PRO capabilities |
| Job title | 25 | Business relevance of the contact |
| Email domain | 15 | Supporting business-context signal |
| Company size | 15 | Target customer segment alignment |
| Contacts in account | 10 | Potential contract value |
| **Total** | **100** | |

Non-PRO inquiries receive a maximum score of 10.

The initial weights are manually specified based on exploratory findings and business reasoning. Alternative feature sets and learned weights are evaluated in [Model Comparison](model_comparison.md).

## 6. Limitations

- Small synthetic dataset with only 58 won deals.
- Historical disqualification is a proxy for low fit, not a confirmed negative purchase outcome.
- Revenue analysis is conditional on historically won deals.
- Feature selection and manual rules are informed by the full dataset, making subsequent historical evaluation exploratory.