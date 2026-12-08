from collections.abc import Callable
from typing import Any

from src.schemas import Lead
from src.text_features import categorize_need


UNKNOWN = "unknown"


def normalize_text(value: str | None) -> str:
    if value is None:
        return UNKNOWN

    value = value.strip().lower()

    if value in {"", "nan", "none", "null", "n/a"}:
        return UNKNOWN

    return value


def preprocess(
    lead: Lead,
    text_classifier: Callable = categorize_need,
) -> dict[str, Any]:

    return {
        "country": normalize_text(lead.country),
        "company_size": normalize_text(lead.company_size),
        "industry": normalize_text(lead.industry),
        "job_title": normalize_text(lead.job_title),
        "email_domain_type": normalize_text(
            lead.email_domain_type
        ),
        "contacts_in_account": lead.contacts_in_account,
        "current_monthly_spend_eur": (
            lead.current_monthly_spend_eur
        ),
        "need_category": text_classifier(
            lead.need_free_text
        ),
    }
