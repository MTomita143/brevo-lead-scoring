import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.batch import read_leads, row_to_lead
from src.scoring import score_lead
from src.targets import make_target, LOST_TARGETS
from src.ml_preprocessing import (
    build_features,
    make_preprocessor,
)
from src.evaluate import evaluate_scores


SEED = 42
N_SPLITS = 5


def get_model_configs():

    yield "Linear", {}, LinearRegression()

    for alpha in [0.1, 1, 10, 100]:

        yield (
            "Ridge",
            {"alpha": alpha},
            Ridge(alpha=alpha),
        )

    for alpha in [0.1, 0.5, 1, 5]:

        yield (
            "Lasso",
            {"alpha": alpha},
            Lasso(
                alpha=alpha,
                max_iter=20000,
            ),
        )

    for depth, leaf in product(
        [2, 3, 4, 5],
        [10, 20, 30],
    ):

        params = {
            "max_depth": depth,
            "min_samples_leaf": leaf,
        }

        yield (
            "Tree",
            params,
            DecisionTreeRegressor(
                **params,
                random_state=SEED,
            ),
        )


def normalize_scores(predictions):

    return np.rint(
        np.clip(predictions, 1, 100)
    ).astype(int)


def run_experiments(input_path, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = read_leads(input_path)
    data = data.reset_index(drop=True)

    features = build_features(data)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(features, data["outcome"])
    )

    fold_ids = np.zeros(len(data), dtype=int)

    for fold_id, (_, val_idx) in enumerate(splits):
        fold_ids[val_idx] = fold_id

    results = []

    predictions = data[
        ["lead_id", "outcome", "won_mrr_eur"]
    ].copy()

    predictions["fold"] = fold_ids

    def record_result(
        model_name,
        lost_target,
        params,
        scores,
        evaluation_type,
    ):

        experiment_id = (
            f"experiment_{len(results):03d}"
        )

        metrics = evaluate_scores(
            data, scores
        )

        results.append({
            "experiment_id": experiment_id,
            "model": model_name,
            "lost_target": lost_target,
            "params": json.dumps(params),
            "evaluation": evaluation_type,
            **metrics,
        })

        predictions[experiment_id] = scores

        print(
            f"{experiment_id} | "
            f"{model_name:8s} | "
            f"lost={str(lost_target):4s} | "
            f"AUC={metrics['auc']:.4f} | "
            f"TNR@90={metrics['tnr_90']:.4f} | "
            f"TNR@95={metrics['tnr_95']:.4f}"
        )

    # Existing rule-based baseline.
    rule_scores = np.array([
        score_lead(row_to_lead(row)).score
        for _, row in data.iterrows()
    ])

    record_result(
        "Rules",
        None,
        {},
        rule_scores,
        "exploratory_baseline",
    )

    # Regression experiments.
    for lost_target in LOST_TARGETS:

        target = make_target(
            data, lost_target
        )

        for model_name, params, model in get_model_configs():

            pipeline = Pipeline([
                (
                    "preprocessor",
                    make_preprocessor(
                        scale=model_name != "Tree"
                    ),
                ),
                ("model", model),
            ])

            oof_predictions = cross_val_predict(
                pipeline,
                features,
                target,
                cv=splits,
                method="predict",
            )

            scores = normalize_scores(
                oof_predictions
            )

            record_result(
                model_name,
                lost_target,
                params,
                scores,
                "5-fold_oof",
            )

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        ["tnr_90", "tnr_95", "auc"],
        ascending=False,
    )

    summary.to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / "oof_predictions.csv",
        index=False,
    )

    columns = [
        "model",
        "lost_target",
        "params",
        "auc",
        "tnr_90",
        "tnr_95",
        "mrr_coverage_90",
    ]

    print("\n=== Top 15 configurations ===")

    print(
        summary[columns]
        .head(15)
        .round(4)
        .to_string(index=False)
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/data.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/model_comparison",
    )

    args = parser.parse_args()

    run_experiments(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
