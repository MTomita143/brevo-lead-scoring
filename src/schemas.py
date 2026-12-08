"""
define inputs and output via API
- Exclude outcome, deal_id, won_mrr_eur
"""


from pydantic import BaseModel, ConfigDict, Field


class Lead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead_id: str = Field(min_length=1)
    created_at: str | None = None
    company_name: str | None = None
    country: str | None = None
    company_size: str | None = None
    industry: str | None = None
    job_title: str | None = None
    email_domain_type: str | None = None
    contacts_in_account: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    current_monthly_spend_eur: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    need_free_text: str | None = None


class ScoreResult(BaseModel):
    score: int = Field(ge=1, le=100)
    rationale: str
    score_version: str
