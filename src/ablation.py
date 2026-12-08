import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.batch import read_leads, row_to_lead
from src.scoring import score_lead
from src.targets import make_target, LOST_TARGETS
from src.ml_preprocessing import build_features
from src.evaluate import evaluate_scores
from src.train import (
    get_model_configs,
    normalize_scores,
    SEED,
    N_SPLITS,
)
from src.rule_features import (
    build_rule_features,
    reconstruct_rule_scores,
    apply_non_pro_cap,
)


SELECTED_CATEGORICAL = [
    "need_category",
    "job_title",
    "email_domain_type",
    "company_size",
]

SELECTED_NUMERICAL = [
    "contacts_in_account",
]


def selected_preprocessor(scale=True):

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
            ),
        ),
    ]

    if scale:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    return ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            SELECTED_CATEGORICAL,
        ),
        (
            "numerical",
            Pipeline(numerical_steps),
            SELECTED_NUMERICAL,
        ),
    ])


def get_rule_model_configs():

    yield "Linear", {}, LinearRegression()

    yield (
        "Positive Linear",
        {},
        LinearRegression(positive=True),
    )

    for alpha in [0.01, 0.1, 1, 10]:

        yield (
            "Ridge",
            {"alpha": alpha},
            Ridge(alpha=alpha),
        )

        yield (
            "Positive Ridge",
            {"alpha": alpha},
            Ridge(
                alpha=alpha,
                positive=True,
            ),
        )

    for alpha in [0.01, 0.1, 0.5, 1]:

        yield (
            "Lasso",
            {"alpha": alpha},
            Lasso(
                alpha=alpha,
                max_iter=20000,
            ),
        )


def run_ablation(input_path, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = read_leads(input_path)
    data = data.reset_index(drop=True)

    selected_features = build_features(data)

    rule_features = build_rule_features(data)

    original_scores = np.array([
        score_lead(row_to_lead(row)).score
        for _, row in data.iterrows()
    ])

    reconstructed_scores = reconstruct_rule_scores(data)

    # Ensure that rule-derived features faithfully
    # reproduce the existing rule-based scoring model.
    if not np.array_equal(
        original_scores,
        reconstructed_scores,
    ):
        raise RuntimeError(
            "Rule reconstruction does not match "
            "the existing scoring model."
        )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(
            selected_features,
            data["outcome"],
        )
    )

    results = []

    predictions = data[
        ["lead_id", "outcome", "won_mrr_eur"]
    ].copy()

    fold_ids = np.zeros(len(data), dtype=int)

    for fold_id, (_, val_idx) in enumerate(splits):
        fold_ids[val_idx] = fold_id

    predictions["fold"] = fold_ids

    def record(
        feature_set,
        model_name,
        lost_target,
        params,
        scores,
        capped=False,
    ):

        experiment_id = (
            f"ablation_{len(results):03d}"
        )

        metrics = evaluate_scores(
            data, scores
        )

        results.append({
            "experiment_id": experiment_id,
            "feature_set": feature_set,
            "model": model_name,
            "lost_target": lost_target,
            "params": json.dumps(params),
            "non_pro_cap": capped,
            **metrics,
        })

        predictions[experiment_id] = scores

        print(
            f"{experiment_id} | "
            f"{feature_set:12s} | "
            f"{model_name:15s} | "
            f"lost={str(lost_target):4s} | "
            f"cap={str(capped):5s} | "
            f"AUC={metrics['auc']:.4f} | "
            f"TNR@90={metrics['tnr_90']:.4f}"
        )

    record(
        "manual_rules",
        "Rules",
        None,
        {},
        original_scores,
        capped=True,
    )

    for lost_target in LOST_TARGETS:

        target = make_target(
            data, lost_target
        )

        # Experiment A:
        # Keep the original ML representation,
        # but use only rule-selected features.
        for name, params, model in get_model_configs():

            pipeline = Pipeline([
                (
                    "preprocessor",
                    selected_preprocessor(
                        scale=name != "Tree"
                    ),
                ),
                ("model", model),
            ])

            scores = normalize_scores(
                cross_val_predict(
                    pipeline,
                    selected_features,
                    target,
                    cv=splits,
                )
            )

            record(
                "selected",
                name,
                lost_target,
                params,
                scores,
            )

        # Experiment B:
        # Learn weights over normalized rule components.
        for name, params, model in get_rule_model_configs():

            scores = normalize_scores(
                cross_val_predict(
                    model,
                    rule_features,
                    target,
                    cv=splits,
                )
            )

            record(
                "rule_derived",
                name,
                lost_target,
                params,
                scores,
            )

            # Preserve the explicit business constraint.
            capped_scores = apply_non_pro_cap(
                data, scores
            )

            record(
                "rule_derived",
                name,
                lost_target,
                params,
                capped_scores,
                capped=True,
            )

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        ["tnr_90", "tnr_95", "auc"],
        ascending=False,
    )

    summary.to_csv(
        output_dir / "ablation_results.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / "oof_predictions.csv",
        index=False,
    )

    columns = [
        "feature_set",
        "model",
        "lost_target",
        "params",
        "non_pro_cap",
        "auc",
        "tnr_90",
        "tnr_95",
        "mrr_coverage_90",
    ]

    print("\n=== Top 20 configurations ===")

    print(
        summary[columns]
        .head(20)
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
        default="outputs/ablation",
    )

    args = parser.parse_args()

    run_ablation(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
