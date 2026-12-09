import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score

from src.batch import read_leads, row_to_lead
from src.scoring import score_lead
from src.evaluate import operating_point

COLORS = {
    "disqualified": "#C47D70",
    "lost": "#C6A15B",
    "won": "#559C83",
}

THRESHOLD_STYLES = {
    0.90: ":",
    0.95: "-",
    1.00: "--",
}

TARGET_RECALLS = [0.90, 0.95, 1.00]


def threshold_metrics(data, scores, threshold):

    selected = scores >= threshold

    won = data["outcome"].eq("won").to_numpy()
    lost = data["outcome"].eq("lost").to_numpy()
    dq = data["outcome"].eq("disqualified").to_numpy()

    mrr = pd.to_numeric(
        data["won_mrr_eur"],
        errors="coerce",
    ).fillna(0).to_numpy()

    return {
        "threshold": threshold,

        "won_retained": int((won & selected).sum()),
        "won_missed": int((won & ~selected).sum()),
        "won_recall": selected[won].mean(),

        "lost_retained": int((lost & selected).sum()),
        "lost_rejected": int((lost & ~selected).sum()),
        "lost_retention_rate": selected[lost].mean(),

        "dq_retained": int((dq & selected).sum()),
        "dq_rejected": int((dq & ~selected).sum()),
        "dq_rejection_rate": (~selected[dq]).mean(),

        "total_selected": int(selected.sum()),
        "total_rejected": int((~selected).sum()),
        "selection_rate": selected.mean(),

        "mrr_retained_eur": mrr[won & selected].sum(),
        "mrr_missed_eur": mrr[won & ~selected].sum(),
        "mrr_coverage": (
            mrr[won & selected].sum() / mrr[won].sum()
        ),
    }


def plot_roc(data, scores, operating_points, output_dir):

    mask = data["outcome"].isin(
        ["won", "disqualified"]
    ).to_numpy()

    labels = (
        data.loc[mask, "outcome"] == "won"
    ).astype(int)

    fpr, tpr, _ = roc_curve(
        labels,
        scores[mask],
        drop_intermediate=False,
    )

    auc = roc_auc_score(labels, scores[mask])

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        color="#173D65",
        linewidth=2,
        label=f"Manual rules (AUC = {auc:.3f})",
    )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        alpha=0.5,
    )

    for target, point in operating_points:

        x = 1 - point["tnr"]
        y = point["tpr"]

        ax.scatter(x, y, s=60, zorder=5)

        ax.annotate(
            f"{target:.0%} recall\n"
            f"Threshold: {point['threshold']:.0f}",
            (x, y),
            xytext=(8, -30),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC Curve — Won vs Disqualified",
        xlim=(0, 1),
        ylim=(0, 1.05),
    )

    ax.legend(loc="lower right")
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(
        output_dir / "roc_curve.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_threshold_sensitivity(
    sweep,
    operating_points,
    output_dir,
):

    fig, ax = plt.subplots(figsize=(9, 5))

    curves = [
        ("won_recall", "Won recall", "#173D65"),
        ("dq_rejection_rate", "DQ rejection", "#568B75"),
        ("mrr_coverage", "MRR coverage", "#B58D45"),
        ("selection_rate", "Lead selection rate", "#8793A3"),
    ]

    for column, label, color in curves:

        ax.plot(
            sweep["threshold"],
            sweep[column],
            label=label,
            color=color,
            linewidth=2,
        )

    for target, point in operating_points:

        ax.axvline(
            point["threshold"],
            linestyle=THRESHOLD_STYLES[target],
            color="#333333",
            linewidth=1.8 if target == 0.95 else 1.2,
            alpha=0.85,
            label=(
                f"{target:.0%} recall target "
                f"(τ={point['threshold']:.0f})"
            ),
        )

    ax.set(
        xlabel="Score threshold",
        ylabel="Rate",
        title="Threshold Sensitivity",
        xlim=(1, 100),
        ylim=(0, 1.05),
    )

    ax.legend()
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(
        output_dir / "threshold_sensitivity.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_score_distribution(
    data,
    scores,
    operating_points,
    output_dir,
):

    fig, axes = plt.subplots(
        3, 1,
        figsize=(9, 8),
        sharex=True,
    )

    bins = np.arange(0, 106, 5)

    for ax, outcome in zip(
        axes,
        ["disqualified", "lost", "won"],
    ):

        mask = data["outcome"].eq(outcome).to_numpy()

        ax.hist(
            scores[mask],
            bins=bins,
            color=COLORS[outcome],
            edgecolor="white",
        )

        for target, point in operating_points:

            ax.axvline(
                point["threshold"],
                linestyle=THRESHOLD_STYLES[target],
                color="#333333",
                linewidth=1.8 if target == 0.95 else 1.2,
                alpha=0.85,
                label=(
                    f"{target:.0%} recall target "
                    f"(τ={point['threshold']:.0f})"
                ),
            )

        ax.set_title(
            f"{outcome.capitalize()} (n={mask.sum()})",
            loc="left",
        )

        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.1)

    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Fit score")
    axes[-1].set_xlim(0, 105)

    fig.suptitle("Score Distribution by Outcome")

    fig.tight_layout()
    fig.savefig(
        output_dir / "score_distribution.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def run_analysis(input_path, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = read_leads(input_path)
    data = data.reset_index(drop=True)

    scores = np.array([
        score_lead(row_to_lead(row)).score
        for _, row in data.iterrows()
    ])

    # Evaluate all possible integer thresholds.
    sweep = pd.DataFrame([
        threshold_metrics(data, scores, threshold)
        for threshold in range(1, 102)
    ])

    sweep.to_csv(
        output_dir / "threshold_sweep.csv",
        index=False,
    )

    results = []
    operating_points = []

    for target in TARGET_RECALLS:

        point = operating_point(
            data,
            scores,
            target,
        )

        operating_points.append((target, point))

        metrics = threshold_metrics(
            data,
            scores,
            point["threshold"],
        )

        results.append({
            "target_recall": target,
            **metrics,
        })

    summary = pd.DataFrame(results)

    summary.to_csv(
        output_dir / "threshold_comparison.csv",
        index=False,
    )

    print("\n=== Threshold comparison ===")

    print(
        summary.set_index("target_recall")
        .T
        .round(4)
        .to_string()
    )

    plot_roc(
        data,
        scores,
        operating_points,
        output_dir,
    )

    plot_threshold_sensitivity(
        sweep,
        operating_points,
        output_dir,
    )

    plot_score_distribution(
        data,
        scores,
        operating_points,
        output_dir,
    )

    # Inspect historically won leads below each threshold.
    for target, point in operating_points:

        missed = data[
            data["outcome"].eq("won")
            & (scores < point["threshold"])
        ].copy()

        missed["score"] = scores[
            data["outcome"].eq("won").to_numpy()
            & (scores < point["threshold"])
        ]

        suffix = int(target * 100)

        missed.to_csv(
            output_dir / f"missed_won_{suffix}.csv",
            index=False,
        )

    print(f"\nResults saved to {output_dir}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/data.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/threshold_analysis",
    )

    args = parser.parse_args()

    run_analysis(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
