from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


THRESHOLD = 58

df = pd.read_csv("outputs/scored_leads_hybrid.csv")

df["prioritization"] = np.where(
    df["score"] >= THRESHOLD,
    "Prioritized",
    "Deprioritized",
)

outcomes = ["won", "lost", "disqualified"]
columns = ["Prioritized", "Deprioritized"]

counts = pd.crosstab(
    df["outcome"],
    df["prioritization"],
).reindex(
    index=outcomes,
    columns=columns,
    fill_value=0,
)

rates = counts.div(counts.sum(axis=1), axis=0)

cmap = LinearSegmentedColormap.from_list(
    "navy",
    ["#F2F5F9", "#83A9CA", "#142D4E"],
)

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.imshow(
    rates.values,
    cmap=cmap,
    vmin=0,
    vmax=1,
    aspect="auto",
)

for i in range(len(outcomes)):
    for j in range(len(columns)):

        count = counts.iloc[i, j]
        rate = rates.iloc[i, j]

        color = "white" if rate > 0.65 else "#142D4E"

        ax.text(
            j, i - 0.10,
            str(count),
            ha="center",
            va="center",
            fontsize=23,
            fontweight="bold",
            color=color,
        )

        ax.text(
            j, i + 0.18,
            f"{rate:.1%}",
            ha="center",
            va="center",
            fontsize=11,
            color=color,
        )

ax.set_xticks(
    [0, 1],
    [
        "Prioritized\nScore ≥ 58",
        "Deprioritized\nScore < 58",
    ],
)

ax.set_yticks(
    range(len(outcomes)),
    [
        f"{outcome.capitalize()} (n={counts.loc[outcome].sum()})"
        for outcome in outcomes
    ],
)

ax.xaxis.tick_top()
ax.tick_params(length=0, pad=10)

ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)

ax.grid(
    which="minor",
    color="white",
    linewidth=3,
)

ax.tick_params(which="minor", length=0)

for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title(
    "Lead Prioritization by Historical Outcome",
    fontsize=14,
    fontweight="bold",
    pad=20,
)

fig.text(
    0.5, 0.02,
    "Retrospective evaluation · 300 leads · Threshold 58",
    ha="center",
    fontsize=10,
    color="#64748B",
)

output = Path(
    "docs/assets/evaluation/prioritization_matrix.png"
)
output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output,
    dpi=200,
    bbox_inches="tight",
    facecolor="white",
)

print(counts)
print(f"\nSaved: {output}")
