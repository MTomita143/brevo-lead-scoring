"""
Test
- text categorization
- score range
- unknown categories
- Non-pro inquiry
- outcome leakage
- invalid numeric value
"""

import pytest
from pydantic import ValidationError

from src.schemas import Lead
from src.scoring import score_lead
from src.text_features import categorize_need


def test_text_categorization():
    assert categorize_need(
        "Migrating from Mailchimp"
    ) == "Migration / Switching"

    assert categorize_need(
        "Looking for a job in sales"
    ) == "Non-PRO inquiry"

    assert categorize_need(None) == "Unknown / Other"


def test_score_range():
    result = score_lead(
        Lead(lead_id="L-001")
    )

    assert 1 <= result.score <= 100
    assert result.rationale
    assert result.score_version


def test_unknown_categories():
    result = score_lead(
        Lead(
            lead_id="L-002",
            company_size="unseen-size",
            job_title="unseen-title",
            email_domain_type="unknown-domain",
        )
    )

    assert 1 <= result.score <= 100


def test_non_pro_inquiry():
    lead = Lead(
        lead_id="L-003",
        company_size="51-200",
        job_title="CMO",
        email_domain_type="corporate",
        contacts_in_account=100000,
        need_free_text="Looking for a job in sales",
    )

    assert score_lead(lead).score <= 10


def test_deterministic_scoring():
    lead = Lead(
        lead_id="L-004",
        need_free_text="Migrating from Mailchimp",
    )

    assert score_lead(lead) == score_lead(lead)


def test_outcome_leakage():
    with pytest.raises(ValidationError):
        Lead.model_validate({
            "lead_id": "L-005",
            "outcome": "won",
            "won_mrr_eur": 1000,
        })


def test_invalid_numeric_value():
    with pytest.raises(ValidationError):
        Lead(
            lead_id="L-006",
            contacts_in_account=-10,
        )
