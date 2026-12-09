import argparse
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.metrics import roc_auc_score

from src.batch import read_leads, row_to_lead
from src.preprocessing import preprocess
from src.scoring import calculate_points
from src.text_features import categorize_need
from src.evaluate import operating_point
from src.llm_classifier import LLMClassifier
from src.hybrid_classifier import HybridClassifier


THRESHOLD = 58

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


def score_with_category(features, category):

    features = {
        **features,
        "need_category": category,
    }

    points = calculate_points(features)

    score = sum(points.values())

    if category == "Non-PRO inquiry":
        score = min(score, 10)

    return int(max(1, min(100, score)))


def evaluate(data, scores):

    scores = np.asarray(scores)

    won = data["outcome"].eq("won").to_numpy()

    dq = (
        data["outcome"]
        .eq("disqualified")
        .to_numpy()
    )

    lost = data["outcome"].eq("lost").to_numpy()

    binary_mask = won | dq

    auc = roc_auc_score(
        won[binary_mask],
        scores[binary_mask],
    )

    # Best operating points at minimum recall constraints.
    points = {}

    for target in [0.90, 0.95]:

        point = operating_point(
            data,
            scores,
            target,
        )

        points[f"operating_point_{target}"] = point

    # Fixed production threshold.
    selected = scores >= THRESHOLD

    mrr = (
        pd.to_numeric(
            data["won_mrr_eur"],
            errors="coerce",
        )
        .fillna(0)
        .to_numpy()
    )

    summary = {
        "roc_auc": auc,
        "won_recall_at_58": selected[won].mean(),
        "dq_rejection_at_58": (~selected[dq]).mean(),
        "lost_retention_at_58": selected[lost].mean(),
        "mrr_coverage_at_58": (
            mrr[won & selected].sum()
            / mrr[won].sum()
        ),
        "won_retained_at_58": int(
            (won & selected).sum()
        ),
        "dq_rejected_at_58": int(
            (dq & ~selected).sum()
        ),
        "mrr_retained_at_58": (
            mrr[won & selected].sum()
        ),
        "leads_prioritized_at_58": int(
            selected.sum()
        ),
        "selection_rate_at_58": selected.mean(),
    }

    return summary, points


def run(input_path, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = read_leads(input_path)

    print("Historical leads:", len(data))

    llm = LLMClassifier(MODEL_NAME)

    hybrid = HybridClassifier(
        llm,
        strategy="broad",
    )

    # Cache identical inquiries to avoid redundant inference.
    cache = {}

    records = []

    for i, row in data.iterrows():

        lead = row_to_lead(row)

        features = preprocess(lead)

        text = lead.need_free_text or ""

        if text not in cache:

            rule_category = categorize_need(text)

            llm_category = llm.classify(text)

            # Reuse the same LLM prediction for Hybrid.
            if (
                text.strip()
                and rule_category
                in hybrid.fallback_categories
            ):

                hybrid_category = llm_category

            else:

                hybrid_category = rule_category

            cache[text] = {
                "Rules": rule_category,
                "Hybrid": hybrid_category,
                "LLM": llm_category,
            }

        categories = cache[text]

        record = {
            "lead_id": lead.lead_id,
            "outcome": row["outcome"],
            "won_mrr_eur": row["won_mrr_eur"],
            "need_free_text": text,
        }

        for method, category in categories.items():

            record[f"{method}_category"] = category

            record[f"{method}_score"] = (
                score_with_category(
                    features,
                    category,
                )
            )

        records.append(record)

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(data)}")

    predictions = pd.DataFrame(records)

    summaries = []
    operating_points = []

    for method in ["Rules", "Hybrid", "LLM"]:

        scores = predictions[
            f"{method}_score"
        ].to_numpy()

        summary, points = evaluate(data, scores)

        summary["method"] = method

        summaries.append(summary)

        for name, point in points.items():

            print(f"\n{method} — {name}")
            print(point)

            operating_points.append({
                "method": method,
                "target": name,
                **point,
            })

    summary_df = pd.DataFrame(summaries)

    predictions.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    summary_df.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    pd.DataFrame(operating_points).to_csv(
        output_dir / "operating_points.csv",
        index=False,
    )

    print("\n=== Historical evaluation ===")
    print(summary_df.round(4).to_string(index=False))

    print("\n=== Classification distributions ===")

    for method in ["Rules", "Hybrid", "LLM"]:

        print(f"\n{method}")

        print(
            predictions[f"{method}_category"]
            .value_counts()
            .to_string()
        )

    print("\n=== Category agreement with Rules ===")

    for method in ["Hybrid", "LLM"]:

        agreement = (
            predictions[f"{method}_category"]
            == predictions["Rules_category"]
        ).mean()

        print(f"{method}: {agreement:.2%}")

    print("\nUnique inquiries:", len(cache))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/data.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/historical_comparison",
    )

    args = parser.parse_args()

    run(
        args.input,
        args.output,
    )
