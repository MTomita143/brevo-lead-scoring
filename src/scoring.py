"""
Rule based scoring
- need category: 35
- job title: 25
- email domain: 15
- company size: 15
- contacts in account: 10
"""

from src.schemas import Lead, ScoreResult
from src.preprocessing import preprocess


SCORE_VERSION = "rules_v1"


NEED_POINTS = {
    "Migration / Switching": 35,
    "Advanced business needs": 32,
    "Early-stage adoption": 15,
    "General exploration": 8,
    "Non-PRO inquiry": 0,
    "Unknown / Other": 5,
}

JOB_POINTS = {
    "cmo": 25,
    "founder & ceo": 25,
    "head of crm": 25,
    "growth lead": 22,
    "marketing manager": 22,
    "developer": 5,
    "freelancer": 5,
    "assistant": 0,
    "student": 0,
    "intern": 0,
    "unknown": 8,
}

EMAIL_POINTS = {
    "corporate": 15,
    "free": 3,
    "unknown": 5,
}

SIZE_POINTS = {
    "1-10": 5,
    "11-50": 8,
    "51-200": 15,
    "201-1000": 15,
    "1000+": 8,
    "unknown": 5,
}


def score_contacts(value: float | None) -> int:
    if value is None:
        return 3
    if value >= 100_000:
        return 10
    if value >= 10_000:
        return 8
    if value >= 1_000:
        return 5
    if value > 0:
        return 2
    return 0


def calculate_points(features: dict) -> dict[str, int]:
    return {
        "need_category": NEED_POINTS.get(
            features["need_category"], 5
        ),
        "job_title": JOB_POINTS.get(
            features["job_title"], 8
        ),
        "email_domain_type": EMAIL_POINTS.get(
            features["email_domain_type"], 5
        ),
        "company_size": SIZE_POINTS.get(
            features["company_size"], 5
        ),
        "contacts_in_account": score_contacts(
            features["contacts_in_account"]
        ),
    }


def generate_rationale(
    features: dict,
    points: dict[str, int],
) -> str:

    category = features["need_category"]

    if category == "Non-PRO inquiry":
        return (
            "Low fit because the inquiry is unrelated "
            "to a PRO sales opportunity."
        )

    reasons = {
        "need_category": {
            "Migration / Switching":
                "a concrete migration need",
            "Advanced business needs":
                "specific advanced business requirements",
            "Early-stage adoption":
                "an early-stage adoption need",
            "General exploration":
                "an exploratory inquiry",
            "Unknown / Other":
                "limited information about customer needs",
        }.get(category, "unclear customer needs"),

        "job_title": (
            f"the contact's role ({features['job_title']})"
            if features["job_title"] != "unknown"
            else "an unspecified contact role"
        ),

        "email_domain_type": (
            "a corporate email domain"
            if features["email_domain_type"] == "corporate"
            else "a non-corporate or unspecified email domain"
        ),

        "company_size": (
            f"a company size of {features['company_size']}"
            if features["company_size"] != "unknown"
            else "an unspecified company size"
        ),

        "contacts_in_account": (
            f"{features['contacts_in_account']:,.0f} "
            "existing contacts"
            if features["contacts_in_account"] is not None
            else "an unspecified contact volume"
        ),
    }

    # Normalize contributions relative to each feature's weight.
    max_points = {
        "need_category": 35,
        "job_title": 25,
        "email_domain_type": 15,
        "company_size": 15,
        "contacts_in_account": 10,
    }

    raw_score = sum(points.values())

    if raw_score >= 70:
        level = "High"
    elif raw_score >= 40:
        level = "Moderate"
    else:
        level = "Low"

    # Explain both strong and weak contributing signals.
    ranked = sorted(
        points,
        key=lambda key: points[key] / max_points[key],
        reverse=(level == "High"),
    )

    selected = [reasons[key] for key in ranked[:3]]

    return (
        f"{level} fit based on "
        f"{selected[0]}, {selected[1]}, "
        f"and {selected[2]}."
    )


def score_lead(lead: Lead, text_classifier=None) -> ScoreResult:
    if text_classifier is None:
        features = preprocess(lead)
    else:
        features = preprocess(
            lead,
            text_classifier=text_classifier,
        )
    points = calculate_points(features)

    score = sum(points.values())

    # Explicit non-sales inquiries should not receive
    # a high score because of unrelated positive signals.
    if features["need_category"] == "Non-PRO inquiry":
        score = min(score, 10)

    score = max(1, min(100, score))

    return ScoreResult(
        score=int(score),
        rationale=generate_rationale(features, points),
        score_version=SCORE_VERSION,
    )
