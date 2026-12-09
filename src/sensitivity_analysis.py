import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.batch import read_leads, row_to_lead
from src.preprocessing import preprocess
from src.scoring import calculate_points
from src.evaluate import operating_point
from src.evaluate_robustness import PROFILES
from src.schemas import Lead


THRESHOLD = 58

CATEGORIES = [
    "Migration / Switching",
    "Advanced business needs",
    "Early-stage adoption",
    "General exploration",
    "Non-PRO inquiry",
    "Unknown / Other",
]

POINT_SCHEMES = {
    "Original": dict(zip(
        CATEGORIES, [35, 32, 15, 8, 0, 5]
    )),
    "Mild": dict(zip(
        CATEGORIES, [35, 32, 20, 15, 0, 5]
    )),
    "Moderate": dict(zip(
        CATEGORIES, [35, 33, 25, 20, 0, 5]
    )),
    "Strong": dict(zip(
        CATEGORIES, [35, 33, 28, 25, 0, 5]
    )),
}

METHODS = [
    "Rules",
    "Strict Hybrid",
    "Broad Hybrid",
    "LLM",
]


def structured_score(lead):

    features = preprocess(lead)
    points = calculate_points(features)

    # Exclude the text classification component.
    return sum(
        value
        for key, value in points.items()
        if key != "need_category"
    )


def calculate_scores(base_scores, categories, scheme):

    base_scores = np.asarray(base_scores)
    categories = np.asarray(categories)

    points = np.array([
        scheme[category]
        for category in categories
    ])

    scores = base_scores + points

    # Preserve the existing Non-PRO constraint.
    scores = np.where(
        categories == "Non-PRO inquiry",
        np.minimum(scores, 10),
        scores,
    )

    return np.clip(scores, 1, 100).astype(int)


def add_hybrid_categories(data):

    rules = data["Rules"]
    llm = data["LLM"]

    data["Strict Hybrid"] = np.where(
        rules.eq("Unknown / Other"),
        llm,
        rules,
    )

    data["Broad Hybrid"] = np.where(
        rules.isin([
            "Unknown / Other",
            "General exploration",
        ]),
        llm,
        rules,
    )

    return data


def prepare_historical(data_path, prediction_path):

    data = read_leads(data_path)

    data["base_score"] = [
        structured_score(row_to_lead(row))
        for _, row in data.iterrows()
    ]

    predictions = pd.read_csv(
        prediction_path,
        keep_default_na=False,
    )

    predictions = predictions[[
        "lead_id",
        "Rules_category",
        "Hybrid_category",
        "LLM_category",
        "Rules_score",
    ]].rename(columns={
        "Rules_category": "Rules",
        "LLM_category": "LLM",
        "Hybrid_category": "previous_hybrid",
    })

    data = data.merge(
        predictions,
        on="lead_id",
        validate="one_to_one",
    )

    assert len(data) == 300

    data = add_hybrid_categories(data)

    # Check that reconstructed predictions match prior results.
    assert (
        data["Broad Hybrid"]
        == data["previous_hybrid"]
    ).all()

    reconstructed = calculate_scores(
        data["base_score"],
        data["Rules"],
        POINT_SCHEMES["Original"],
    )

    assert np.array_equal(
        reconstructed,
        data["Rules_score"].to_numpy(),
    ), "Original historical scores do not match"

    return data


def prepare_robustness(prediction_path):

    predictions = pd.read_csv(
        prediction_path,
        keep_default_na=False,
    )

    rules = predictions[
        predictions["method"] == "Rules"
    ].copy()

    llm = predictions[
        predictions["method"]
        == "LLM (Qwen2.5-3B-Instruct)"
    ].copy()

    assert len(rules) == 50
    assert len(llm) == 50

    data = rules[[
        "case_id",
        "perturbation",
        "profile_id",
        "expected_category",
        "predicted_category",
        "gt_score",
        "predicted_score",
    ]].rename(columns={
        "predicted_category": "Rules",
        "gt_score": "original_gt_score",
        "predicted_score": "original_rules_score",
    })

    data = data.merge(
        llm[[
            "case_id",
            "predicted_category",
        ]].rename(columns={
            "predicted_category": "LLM",
        }),
        on="case_id",
        validate="one_to_one",
    )

    data["base_score"] = [
        structured_score(
            Lead(
                lead_id="ROBUSTNESS",
                **PROFILES[int(profile_id)],
            )
        )
        for profile_id in data["profile_id"]
    ]

    data = add_hybrid_categories(data)

    # Verify the scoring reconstruction.
    reconstructed_gt = calculate_scores(
        data["base_score"],
        data["expected_category"],
        POINT_SCHEMES["Original"],
    )

    assert np.array_equal(
        reconstructed_gt,
        data["original_gt_score"].to_numpy(),
    ), "Original robustness GT scores do not match"

    reconstructed_rules = calculate_scores(
        data["base_score"],
        data["Rules"],
        POINT_SCHEMES["Original"],
    )

    assert np.array_equal(
        reconstructed_rules,
        data["original_rules_score"].to_numpy(),
    ), "Original robustness predictions do not match"

    return data


def evaluate_historical(data, scores):

    won = data["outcome"].eq("won").to_numpy()
    dq = data["outcome"].eq("disqualified").to_numpy()

    binary = won | dq
    selected = scores >= THRESHOLD

    mrr = (
        pd.to_numeric(
            data["won_mrr_eur"],
            errors="coerce",
        )
        .fillna(0)
        .to_numpy()
    )

    op90 = operating_point(data, scores, 0.90)
    op95 = operating_point(data, scores, 0.95)

    return {
        "auc": roc_auc_score(
            won[binary],
            scores[binary],
        ),
        "tnr90": op90["tnr"],
        "tnr95": op95["tnr"],
        "threshold90": op90["threshold"],
        "threshold95": op95["threshold"],
        "won_recall58": selected[won].mean(),
        "dq_rejection58": (~selected[dq]).mean(),
        "mrr_coverage58": (
            mrr[won & selected].sum()
            / mrr[won].sum()
        ),
        "selection_rate58": selected.mean(),
    }


def evaluate_robustness(data, categories, scores, gt_scores):

    gt_priority = gt_scores >= THRESHOLD
    predicted_priority = scores >= THRESHOLD

    return {
        "accuracy": (
            categories
            == data["expected_category"].to_numpy()
        ).mean(),
        "score_mae": np.abs(
            scores - gt_scores
        ).mean(),
        "threshold_errors": int(
            (gt_priority != predicted_priority).sum()
        ),
        "false_deprioritization": int(
            (gt_priority & ~predicted_priority).sum()
        ),
        "false_prioritization": int(
            (~gt_priority & predicted_priority).sum()
        ),
        "gt_prioritized": int(gt_priority.sum()),
        "predicted_prioritized": int(
            predicted_priority.sum()
        ),
    }


def run(args):

    historical = prepare_historical(
        args.data,
        args.historical,
    )

    robustness = prepare_robustness(
        args.robustness,
    )

    records = []
    historical_details = []
    robustness_details = []

    for scheme_name, scheme in POINT_SCHEMES.items():

        gt_scores = calculate_scores(
            robustness["base_score"],
            robustness["expected_category"],
            scheme,
        )

        for method in METHODS:

            historical_scores = calculate_scores(
                historical["base_score"],
                historical[method],
                scheme,
            )

            robustness_scores = calculate_scores(
                robustness["base_score"],
                robustness[method],
                scheme,
            )

            historical_metrics = evaluate_historical(
                historical,
                historical_scores,
            )

            robustness_metrics = evaluate_robustness(
                robustness,
                robustness[method].to_numpy(),
                robustness_scores,
                gt_scores,
            )

            records.append({
                "scheme": scheme_name,
                "method": method,
                **historical_metrics,
                **robustness_metrics,
            })

            historical_details.append(pd.DataFrame({
                "scheme": scheme_name,
                "method": method,
                "lead_id": historical["lead_id"],
                "outcome": historical["outcome"],
                "category": historical[method],
                "score": historical_scores,
            }))

            robustness_details.append(pd.DataFrame({
                "scheme": scheme_name,
                "method": method,
                "case_id": robustness["case_id"],
                "expected_category": robustness[
                    "expected_category"
                ],
                "predicted_category": robustness[method],
                "gt_score": gt_scores,
                "predicted_score": robustness_scores,
                "score_error": (
                    robustness_scores - gt_scores
                ),
                "threshold_error": (
                    (robustness_scores >= THRESHOLD)
                    != (gt_scores >= THRESHOLD)
                ),
            }))

    results = pd.DataFrame(records)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "summary.csv",
        index=False,
    )

    pd.concat(
        historical_details,
        ignore_index=True,
    ).to_csv(
        output / "historical_predictions.csv",
        index=False,
    )

    pd.concat(
        robustness_details,
        ignore_index=True,
    ).to_csv(
        output / "robustness_predictions.csv",
        index=False,
    )

    print("\n=== Strict Hybrid: original points ===")

    print(
        results[
            (results["scheme"] == "Original")
            & (results["method"] == "Strict Hybrid")
        ].T.to_string(header=False)
    )

    print("\n=== Historical performance ===")

    print(results[[
        "scheme",
        "method",
        "auc",
        "tnr90",
        "tnr95",
        "won_recall58",
        "dq_rejection58",
        "mrr_coverage58",
        "selection_rate58",
    ]].round(4).to_string(index=False))

    print("\n=== Robustness performance ===")

    print(results[[
        "scheme",
        "method",
        "accuracy",
        "score_mae",
        "threshold_errors",
        "false_deprioritization",
        "false_prioritization",
        "gt_prioritized",
    ]].round(4).to_string(index=False))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/data.csv",
    )

    parser.add_argument(
        "--historical",
        default=(
            "outputs/historical_comparison/"
            "predictions.csv"
        ),
    )

    parser.add_argument(
        "--robustness",
        default=(
            "outputs/robustness_3b/"
            "predictions.csv"
        ),
    )

    parser.add_argument(
        "--output",
        default="outputs/sensitivity_analysis",
    )

    run(parser.parse_args())
