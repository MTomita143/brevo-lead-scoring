import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.schemas import Lead
from src.preprocessing import preprocess
from src.scoring import calculate_points
from src.text_features import categorize_need
from src.redaction import redact_text


THRESHOLD = 58

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
]

PROFILES = [
    {
        "job_title": "Marketing Manager",
        "email_domain_type": "corporate",
        "company_size": "51-200",
        "contacts_in_account": 10000,
    },
    {
        "job_title": "Growth Lead",
        "email_domain_type": "corporate",
        "company_size": None,
        "contacts_in_account": 5000,
    },
    {
        "job_title": "Developer",
        "email_domain_type": "corporate",
        "company_size": "51-200",
        "contacts_in_account": 10000,
    },
    {
        "job_title": "Head of CRM",
        "email_domain_type": "free",
        "company_size": "11-50",
        "contacts_in_account": 500,
    },
    {
        "job_title": "Freelancer",
        "email_domain_type": "free",
        "company_size": "1-10",
        "contacts_in_account": 500,
    },
]


def calculate_score(category, text, profile):

    lead = Lead(
        lead_id="ROBUSTNESS-TEST",
        need_free_text=text,
        **profile,
    )

    features = preprocess(lead)
    features["need_category"] = category

    points = calculate_points(features)
    score = sum(points.values())

    if category == "Non-PRO inquiry":
        score = min(score, 10)

    return max(1, min(100, score))


def prepare_dataset(input_path):

    data = pd.read_csv(
        input_path,
        keep_default_na=False,
    )

    assert data["case_id"].is_unique

    # Random but reproducible profile assignment.
    # Each profile is used equally often.
    rng = np.random.default_rng(42)

    profile_ids = np.tile(
        np.arange(len(PROFILES)),
        int(np.ceil(len(data) / len(PROFILES))),
    )[:len(data)]

    rng.shuffle(profile_ids)

    data["profile_id"] = profile_ids

    data["gt_score"] = [
        calculate_score(
            row.expected_category,
            row.text,
            PROFILES[row.profile_id],
        )
        for row in data.itertuples(index=False)
    ]

    return data


def run_classifier(data, method, classifier):

    records = []

    for row in data.itertuples(index=False):

        start = time.perf_counter()

        prediction, llm_called = classifier(row.text)

        predicted_score = calculate_score(
            prediction,
            row.text,
            PROFILES[row.profile_id],
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        gt_priority = row.gt_score >= THRESHOLD
        predicted_priority = predicted_score >= THRESHOLD

        records.append({
            "method": method,
            "case_id": row.case_id,
            "perturbation": row.perturbation,
            "profile_id": row.profile_id,
            "expected_category": row.expected_category,
            "predicted_category": prediction,
            "category_correct": (
                prediction == row.expected_category
            ),
            "gt_score": row.gt_score,
            "predicted_score": predicted_score,
            "score_error": (
                predicted_score - row.gt_score
            ),
            "absolute_score_error": abs(
                predicted_score - row.gt_score
            ),
            "threshold_error": (
                gt_priority != predicted_priority
            ),
            "false_deprioritization": (
                gt_priority and not predicted_priority
            ),
            "false_prioritization": (
                not gt_priority and predicted_priority
            ),
            "latency_ms": latency_ms,
            "llm_called": llm_called,
        })

    return pd.DataFrame(records)


def summarize(results):

    return (
        results.groupby("method", sort=False)
        .agg(
            n=("case_id", "size"),
            category_accuracy=("category_correct", "mean"),
            score_mae=("absolute_score_error", "mean"),
            threshold_errors=("threshold_error", "sum"),
            false_deprioritization=(
                "false_deprioritization", "sum"
            ),
            false_prioritization=(
                "false_prioritization", "sum"
            ),
            p50_ms=("latency_ms", "median"),
            p95_ms=(
                "latency_ms",
                lambda x: x.quantile(0.95),
            ),
            max_ms=("latency_ms", "max"),
            llm_call_rate=("llm_called", "mean"),
        )
        .reset_index()
    )


def run(input_path, output_dir, models):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_dataset(input_path)

    data.to_csv(
        output_dir / "benchmark_with_gt_scores.csv",
        index=False,
    )

    print("Benchmark size:", len(data))
    print(
        "GT prioritized:",
        (data["gt_score"] >= THRESHOLD).sum(),
    )
    print(
        "GT deprioritized:",
        (data["gt_score"] < THRESHOLD).sum(),
    )

    results = []

    # Current production baseline.
    results.append(
        run_classifier(
            data,
            "Rules",
            lambda text: (
                categorize_need(text),
                False,
            ),
        )
    )

    # Isolate the effect of redaction on regex rules.
    results.append(
        run_classifier(
            data,
            "Rules + redaction",
            lambda text: (
                categorize_need(redact_text(text)),
                False,
            ),
        )
    )

    if models:

        import torch
        from src.llm_classifier import LLMClassifier
        from src.hybrid_classifier import HybridClassifier

        for model_name in models:

            print(f"\nLoading {model_name}")

            llm = LLMClassifier(model_name)
            short_name = model_name.split("/")[-1]

            # Exclude model loading from warm latency.
            llm.classify(
                "We need marketing automation."
            )

            results.append(
                run_classifier(
                    data,
                    f"LLM ({short_name})",
                    lambda text: (
                        llm.classify(text),
                        True,
                    ),
                )
            )

            hybrid = HybridClassifier(
                llm,
                strategy="broad",
            )

            results.append(
                run_classifier(
                    data,
                    f"Hybrid ({short_name})",
                    hybrid.classify,
                )
            )

            del hybrid
            del llm

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    results = pd.concat(
        results,
        ignore_index=True,
    )

    summary = summarize(results)

    by_perturbation = (
        results.groupby(
            ["method", "perturbation"]
        )
        .agg(
            accuracy=("category_correct", "mean"),
            score_mae=("absolute_score_error", "mean"),
            threshold_errors=("threshold_error", "sum"),
        )
        .reset_index()
    )

    results.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    by_perturbation.to_csv(
        output_dir / "by_perturbation.csv",
        index=False,
    )

    print("\n=== Overall comparison ===")
    print(summary.round(4).to_string(index=False))

    print("\n=== Accuracy by perturbation ===")
    print(
        by_perturbation.pivot(
            index="method",
            columns="perturbation",
            values="accuracy",
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="benchmarks/text_robustness.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/robustness",
    )

    parser.add_argument(
        "--models",
        nargs="*",
        default=MODELS,
    )

    parser.add_argument(
        "--rules-only",
        action="store_true",
    )

    args = parser.parse_args()

    run(
        args.input,
        args.output,
        [] if args.rules_only else args.models,
    )
