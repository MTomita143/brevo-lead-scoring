import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from src.batch import read_leads
from src.rule_features import (
    build_rule_features,
    non_pro_mask,
    RULE_WEIGHTS,
)
from src.evaluate import evaluate_scores
from src.train import SEED, N_SPLITS


FEATURE_NAMES = list(RULE_WEIGHTS)
MANUAL_WEIGHTS = np.array(list(RULE_WEIGHTS.values()))

STEP = 5

BOUNDS = [
    (20, 60),  # Need
    (10, 40),  # Job
    (5, 30),   # Email
    (5, 30),   # Size
    (0, 25),   # Contacts
]


def generate_weights(constrained=False):

    candidates = []

    for a in range(0, 101, STEP):
        for b in range(0, 101 - a, STEP):
            for c in range(0, 101 - a - b, STEP):
                for d in range(
                    0, 101 - a - b - c, STEP
                ):

                    e = 100 - a - b - c - d

                    weights = [a, b, c, d, e]

                    if constrained:

                        valid = all(
                            lo <= w <= hi
                            for w, (lo, hi)
                            in zip(weights, BOUNDS)
                        )

                        if not valid:
                            continue

                    candidates.append(weights)

    return np.array(candidates)


def predict_scores(features, weights, non_pro):

    scores = features @ weights.T

    # Preserve the existing business constraint.
    scores[non_pro] = np.minimum(
        scores[non_pro], 10
    )

    return np.rint(
        np.clip(scores, 1, 100)
    ).astype(int)


def tnr_at_tpr(scores, outcomes, target_tpr):

    positive_scores = scores[outcomes == "won"]
    negative_scores = scores[outcomes == "disqualified"]

    # Minimum number of won leads to retain.
    required = int(
        np.ceil(target_tpr * len(positive_scores))
    )

    # Highest threshold satisfying the recall constraint.
    thresholds = np.sort(
        positive_scores,
        axis=0,
    )[-required]

    # Scores equal to the threshold are retained.
    tnr = (
        negative_scores < thresholds
    ).mean(axis=0)

    return tnr


def optimize(
    features,
    outcomes,
    non_pro,
    candidates,
):

    scores = predict_scores(
        features,
        candidates,
        non_pro,
    )

    tnr_90 = tnr_at_tpr(
        scores, outcomes, 0.90
    )

    tnr_95 = tnr_at_tpr(
        scores, outcomes, 0.95
    )

    # Prefer weights closer to the manual design
    # when both evaluation metrics are tied.
    distance = np.sum(
        (candidates - MANUAL_WEIGHTS) ** 2,
        axis=1,
    )

    order = np.lexsort((
        distance,
        -tnr_95,
        -tnr_90,
    ))

    best = order[0]

    return candidates[best]


def run_experiments(input_path, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = read_leads(input_path)
    data = data.reset_index(drop=True)

    features = (
        build_rule_features(data)
        [FEATURE_NAMES]
        .to_numpy()
    )

    outcomes = data["outcome"].to_numpy()
    non_pro = non_pro_mask(data)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(features, outcomes)
    )

    results = []
    weight_records = []

    predictions = data[
        ["lead_id", "outcome", "won_mrr_eur"]
    ].copy()

    def record(name, scores, evaluation):

        metrics = evaluate_scores(data, scores)

        results.append({
            "model": name,
            "evaluation": evaluation,
            **metrics,
        })

        predictions[name] = scores

        print(
            f"{name:28s} | "
            f"AUC={metrics['auc']:.4f} | "
            f"TNR@90={metrics['tnr_90']:.4f} | "
            f"TNR@95={metrics['tnr_95']:.4f}"
        )

    manual_scores = predict_scores(
        features,
        MANUAL_WEIGHTS,
        non_pro,
    )

    record(
        "manual_rules",
        manual_scores,
        "exploratory_baseline",
    )

    for constrained in [False, True]:

        name = (
            "constrained"
            if constrained
            else "unconstrained"
        )

        candidates = generate_weights(
            constrained=constrained
        )

        print(f"\n=== {name} ===")
        print(f"Candidates: {len(candidates)}")

        oof_scores = np.zeros(
            len(data), dtype=int
        )

        for fold, (train_idx, val_idx) in enumerate(splits):

            weights = optimize(
                features[train_idx],
                outcomes[train_idx],
                non_pro[train_idx],
                candidates,
            )

            oof_scores[val_idx] = predict_scores(
                features[val_idx],
                weights,
                non_pro[val_idx],
            )

            weight_records.append({
                "search": name,
                "fold": fold,
                **dict(zip(FEATURE_NAMES, weights)),
            })

            print(
                f"Fold {fold}: {weights.tolist()}"
            )

        record(
            f"{name}_oof",
            oof_scores,
            "5-fold_oof",
        )

        # Fit final weights using the complete dataset.
        final_weights = optimize(
            features,
            outcomes,
            non_pro,
            candidates,
        )

        print(
            f"Full-data weights: "
            f"{final_weights.tolist()}"
        )

        weight_records.append({
            "search": name,
            "fold": "full",
            **dict(zip(FEATURE_NAMES, final_weights)),
        })

        fitted_scores = predict_scores(
            features,
            final_weights,
            non_pro,
        )

        record(
            f"{name}_full_fit",
            fitted_scores,
            "in_sample",
        )

    summary = pd.DataFrame(results)
    weights = pd.DataFrame(weight_records)

    summary.to_csv(
        output_dir / "results.csv",
        index=False,
    )

    weights.to_csv(
        output_dir / "weights.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    print("\n=== Model comparison ===")

    columns = [
        "model",
        "evaluation",
        "auc",
        "tnr_90",
        "tnr_95",
        "mrr_coverage_90",
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== Optimized weights ===")
    print(weights.to_string(index=False))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/data.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/weight_optimization",
    )

    args = parser.parse_args()

    run_experiments(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
