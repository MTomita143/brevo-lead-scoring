import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.schemas import Lead
from src.preprocessing import preprocess
from src.scoring import calculate_points
from src.text_features import categorize_need
from src.evaluate_robustness import prepare_dataset, PROFILES


THRESHOLD = 58


def infer_expected_scores(payload):

    lead = Lead(**payload)
    features = preprocess(lead)

    categories = [
        "Migration / Switching",
        "Advanced business needs",
        "Early-stage adoption",
        "General exploration",
        "Non-PRO inquiry",
        "Unknown / Other",
    ]

    scores = {}

    for category in categories:

        features["need_category"] = category
        points = calculate_points(features)

        score = sum(points.values())

        if category == "Non-PRO inquiry":
            score = min(score, 10)

        scores[category] = max(1, min(100, score))

    return scores


def run(args):

    data = prepare_dataset(args.input)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    records = []

    for row in data.itertuples(index=False):

        profile = PROFILES[int(row.profile_id)]

        payload = {
            "lead_id": f"API-BENCH-{row.case_id}",
            "need_free_text": row.text,
            **profile,
        }

        rule_category = categorize_need(row.text)

        expected_route = (
            "llm"
            if rule_category == "Unknown / Other"
            and row.text.strip()
            else "rules"
        )

        start = time.perf_counter()

        response = session.post(
            f"{args.url}/score",
            json=payload,
            timeout=10,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        response.raise_for_status()

        result = response.json()

        predicted_score = result["score"]
        gt_score = row.gt_score

        # Scores do not always uniquely identify categories.
        possible_scores = infer_expected_scores(payload)

        possible_categories = [
            category
            for category, score in possible_scores.items()
            if score == predicted_score
        ]

        records.append({
            "case_id": row.case_id,
            "perturbation": row.perturbation,
            "expected_route": expected_route,
            "score_version": result["score_version"],
            "expected_category": row.expected_category,
            "gt_score": gt_score,
            "predicted_score": predicted_score,
            "possible_categories": "|".join(
                possible_categories
            ),
            "absolute_score_error": abs(
                predicted_score - gt_score
            ),
            "threshold_error": (
                (predicted_score >= THRESHOLD)
                != (gt_score >= THRESHOLD)
            ),
            "latency_ms": latency_ms,
            "under_2s": latency_ms < 2000,
        })

    results = pd.DataFrame(records)

    summaries = []

    for route, group in [
        ("all", results),
        *results.groupby("expected_route"),
    ]:

        summaries.append({
            "route": route,
            "n": len(group),
            "score_mae": (
                group["absolute_score_error"].mean()
            ),
            "threshold_errors": (
                group["threshold_error"].sum()
            ),
            "p50_ms": group["latency_ms"].median(),
            "p95_ms": group["latency_ms"].quantile(0.95),
            "max_ms": group["latency_ms"].max(),
            "under_2s": group["under_2s"].mean(),
            "fallback_count": (
                group["score_version"]
                .eq("hybrid_v2_fallback")
                .sum()
            ),
        })

    summary = pd.DataFrame(summaries)

    results.to_csv(
        output / "predictions.csv",
        index=False,
    )

    summary.to_csv(
        output / "summary.csv",
        index=False,
    )

    print("\n=== End-to-end API benchmark ===")
    print(summary.round(4).to_string(index=False))

    print("\n=== Score versions ===")
    print(results["score_version"].value_counts())

    print("\n=== Requests exceeding two seconds ===")

    print(
        results.loc[
            ~results["under_2s"],
            ["case_id", "expected_route", "latency_ms"],
        ].to_string(index=False)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--input",
        default="benchmarks/text_robustness.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/api_benchmark",
    )

    run(parser.parse_args())
