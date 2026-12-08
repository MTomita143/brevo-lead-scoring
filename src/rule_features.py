import numpy as np
import pandas as pd

from src.batch import row_to_lead
from src.preprocessing import preprocess
from src.scoring import calculate_points


RULE_WEIGHTS = {
    "need_category": 35,
    "job_title": 25,
    "email_domain_type": 15,
    "company_size": 15,
    "contacts_in_account": 10,
}


def build_rule_features(data):

    rows = []

    for _, row in data.iterrows():

        lead = row_to_lead(row)

        features = preprocess(lead)
        points = calculate_points(features)

        # Normalize each component to [0, 1].
        normalized = {
            key: points[key] / weight
            for key, weight in RULE_WEIGHTS.items()
        }

        rows.append(normalized)

    return pd.DataFrame(
        rows,
        index=data.index,
    )


def non_pro_mask(data):

    return np.array([
        preprocess(row_to_lead(row))["need_category"]
        == "Non-PRO inquiry"
        for _, row in data.iterrows()
    ])


def apply_non_pro_cap(data, scores):

    scores = np.asarray(scores).copy()

    mask = non_pro_mask(data)

    scores[mask] = np.minimum(
        scores[mask], 10
    )

    return scores


def reconstruct_rule_scores(data):

    features = build_rule_features(data)

    weights = pd.Series(RULE_WEIGHTS)

    scores = (
        features.mul(weights)
        .sum(axis=1)
        .to_numpy()
    )

    scores = apply_non_pro_cap(data, scores)

    return np.rint(
        np.clip(scores, 1, 100)
    ).astype(int)
