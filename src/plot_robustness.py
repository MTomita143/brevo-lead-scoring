from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


OUTPUT = Path("docs/assets/robustness")
OUTPUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Rules": "#A0A0A0",
    "Strict Hybrid": "#559C83",
    "Broad Hybrid": "#C6A15B",
    "LLM": "#7799BD",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})

results = pd.read_csv(
    "outputs/sensitivity_analysis/summary.csv"
)

results = results[
    results["scheme"] == "Original"
].set_index("method")

methods = [
    "Rules",
    "Strict Hybrid",
    "Broad Hybrid",
    "LLM",
]

results = results.loc[methods]


def save(fig, filename):
    fig.savefig(
        OUTPUT / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


# 1. Historical performance vs robustness

fig, ax = plt.subplots(figsize=(8, 5))

offsets = {
    "Rules": (8, 5),
    "Strict Hybrid": (8, 5),
    "Broad Hybrid": (-35, -20),
    "LLM": (-10, 12),
}

for method, row in results.iterrows():

    ax.scatter(
        row["auc"],
        row["accuracy"] * 100,
        color=COLORS[method],
        s=140 if method == "Strict Hybrid" else 85,
        zorder=3,
    )

    ax.annotate(
        method,
        (row["auc"], row["accuracy"] * 100),
        xytext=offsets[method],
        textcoords="offset points",
        fontsize=10,
    )

ax.set_xlim(0.80, 0.95)
ax.set_ylim(0, 105)

ax.set_xlabel("Historical ROC-AUC (N = 300)")
ax.set_ylabel("Robustness accuracy (%) (N = 50)")
ax.set_title("Historical Performance vs. Text Robustness")

ax.grid(alpha=0.15)

save(fig, "historical_vs_robustness.png")


# 2. Threshold errors

fig, ax = plt.subplots(figsize=(8, 4))

fn = results["false_deprioritization"]
fp = results["false_prioritization"]

ax.barh(
    methods,
    fn,
    color="#C47D70",
    label="False deprioritization",
)

ax.barh(
    methods,
    fp,
    left=fn,
    color="#C6A15B",
    label="False prioritization",
)

for i, method in enumerate(methods):
    total = int(fn[method] + fp[method])
    ax.text(total + 0.3, i, f"{total}/50", va="center")

ax.invert_yaxis()
ax.set_xlim(0, 16)

ax.set_xlabel("Number of threshold errors")
ax.set_title("Impact on Lead Prioritization")
ax.legend(loc="lower right", frameon=False)

save(fig, "threshold_errors.png")


# 3. Privacy-utility trade-off

ner04 = pd.read_csv(
    "outputs/api_benchmark_ner04/summary.csv"
)

ner09 = pd.read_csv(
    "outputs/api_benchmark_ner09/summary.csv"
)

ner04 = ner04[ner04["route"] == "all"].iloc[0]
ner09 = ner09[ner09["route"] == "all"].iloc[0]

labels = [
    "Without NER",
    "NER 0.4",
    "NER 0.9",
]

mae = [
    results.loc["Strict Hybrid", "score_mae"],
    ner04["score_mae"],
    ner09["score_mae"],
]

errors = [
    results.loc["Strict Hybrid", "threshold_errors"],
    ner04["threshold_errors"],
    ner09["threshold_errors"],
]

fig, ax = plt.subplots(figsize=(7, 4))

bars = ax.bar(
    labels,
    mae,
    color=["#7799BD", "#C47D70", "#559C83"],
    width=0.55,
)

for bar, value, error in zip(bars, mae, errors):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.15,
        f"{value:.2f}\n{int(error)} threshold errors",
        ha="center",
        fontsize=10,
    )

ax.set_ylim(0, max(mae) + 2)
ax.set_ylabel("Score MAE")
ax.set_title("Privacy–Utility Trade-off")

save(fig, "privacy_utility.png")

print(f"Figures saved to {OUTPUT}")
