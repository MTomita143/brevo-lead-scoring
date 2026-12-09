import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, roc_curve


def operating_point(
    data: pd.DataFrame,
    scores,
    target_tpr: float,
) -> dict:

    scores = np.asarray(scores, dtype=float)

    # Evaluate Won vs Disqualified only.
    mask = data["outcome"].isin(
        ["won", "disqualified"]
    ).to_numpy()

    labels = (
        data.loc[mask, "outcome"] == "won"
    ).astype(int).to_numpy()

    fpr, tpr, thresholds = roc_curve(
        labels,
        scores[mask],
        drop_intermediate=False,
    )

    valid = np.flatnonzero(tpr >= target_tpr)

    # Minimize FPR while satisfying the recall constraint.
    # Among ties, choose the highest recall.
    best = min(
        valid,
        key=lambda i: (fpr[i], -tpr[i]),
    )

    threshold = float(thresholds[best])
    selected = scores >= threshold

    # Revenue coverage among historically won leads.
    mrr = pd.to_numeric(
        data["won_mrr_eur"],
        errors="coerce",
    ).fillna(0).to_numpy()

    won_mask = (
        data["outcome"] == "won"
    ).to_numpy()

    total_mrr = mrr[won_mask].sum()

    mrr_coverage = (
        mrr[won_mask & selected].sum() / total_mrr
        if total_mrr > 0
        else np.nan
    )

    return {
        "threshold": threshold,
        "tpr": float(tpr[best]),
        "tnr": float(1 - fpr[best]),
        "mrr_coverage": float(mrr_coverage),
        "selection_rate": float(selected.mean()),
    }


def evaluate_scores(
    data: pd.DataFrame,
    scores,
) -> dict:

    scores = np.asarray(scores, dtype=float)

    mask = data["outcome"].isin(
        ["won", "disqualified"]
    ).to_numpy()

    labels = (
        data.loc[mask, "outcome"] == "won"
    ).astype(int).to_numpy()

    results = {
        "auc": roc_auc_score(
            labels, scores[mask]
        ),
    }

    for target_tpr in [0.90, 0.95, 1.00]:

        point = operating_point(
            data, scores, target_tpr
        )

        suffix = int(target_tpr * 100)

        for key, value in point.items():
            results[f"{key}_{suffix}"] = value

    return results
