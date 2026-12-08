"""
Unify scoring and database
"""

from src.schemas import Lead, ScoreResult
from src.scoring import score_lead
from src.database import save_score


def process_lead(lead: Lead) -> ScoreResult:
    result = score_lead(lead)

    save_score(lead, result)

    return result
