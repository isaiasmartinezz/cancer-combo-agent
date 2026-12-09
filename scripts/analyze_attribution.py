"""Where the gain over BO comes from: for every batch of the agent (both arms) and SHELDON,
compare the picks with BO's batch in the same state (the first k shortlist rows). Offline; reads
saved runs only. See ccagent/analysis/attribution.py for the definitions.

Writes runs/analysis/attribution_batches.csv, attribution_summary.csv, fig_positions.png and
fig_added_displaced.png.
Usage: python -m scripts.analyze_attribution
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ccagent.analysis import attribution, logs  # noqa: E402
from ccagent.evaluation import visible_truth  # noqa: E402
from ccagent.strong import PRIMARY, strong_labels  # noqa: E402

OUT = Path("runs/analysis")
SEEDS = [0, 1, 2]
COLOURS = {"SHELDON": "#14996b", "Agent + literature": "#2a78d6",
           "Agent, no literature": "#eb6834"}


def collect() -> tuple[pd.DataFrame, int]:
    strong = strong_labels(visible_truth(), PRIMARY)[0].to_dict()
    records, fallbacks = [], 0
    for seed in SEEDS:
        records += attribution.sheldon_batches(seed, strong)
        for method in logs.AGENT_ARMS:
            rows, missed = attribution.agent_batches(method, seed, strong)
            records += rows
            fallbacks += missed
    return pd.DataFrame(records), fallbacks


def plot_positions(batches: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=200, sharey=True)
    edges = np.arange(0.5, 51, 5)
    for ax, (method, colour) in zip(axes, COLOURS.items(), strict=True):
        positions = [p for ps in batches[batches["method"] == method]["positions"] for p in ps]
        ax.hist(positions, bins=edges, color=colour,
                weights=np.full(len(positions), 100 / len(positions)))
        ax.axvline(10.5, color="#52514e", ls="--", lw=1)
        ax.set_title(method, loc="left", fontsize=11)
        ax.set_xlabel("Shortlist row (BO's batch is rows 1-10)")
    axes[0].set_ylabel("% of picks")
    fig.tight_layout()
    fig.savefig(OUT / "fig_positions.png", facecolor="white")
    plt.close(fig)


def plot_added_displaced(batches: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=200, sharey=True)
    for ax, (method, colour) in zip(axes, COLOURS.items(), strict=True):
        for _, g in batches[batches["method"] == method].groupby("seed"):
            x = g["k"].cumsum() + 10
            ax.plot(x, g["added"].cumsum(), color=colour, lw=1.8)
            ax.plot(x, g["displaced"].cumsum(), color="#52514e", lw=1.2, ls="--")
        ax.set_title(method, loc="left", fontsize=11)
        ax.set_xlabel("Experiments used")
    axes[0].set_ylabel("Strong experiments (cumulative)")
    axes[0].plot([], [], color="#52514e", ls="--", label="displaced (in BO's batch, passed over)")
    axes[0].plot([], [], color="#888", label="added (picked, not in BO's batch)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_added_displaced.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    batches, fallbacks = collect()
    summary = attribution.summarize(batches)
    batches.assign(positions=batches["positions"].map(lambda p: " ".join(map(str, p)))).to_csv(
        OUT / "attribution_batches.csv", index=False)
    summary.to_csv(OUT / "attribution_summary.csv", index=False)
    plot_positions(batches)
    plot_added_displaced(batches)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summary.to_string(index=False))
        print(summary.groupby("method", sort=False)[["hits", "bo_hits", "added", "displaced",
                                                    "net", "mean_overlap"]].mean().round(1))
    print(f"agent rounds that fell back to BO's batch: {fallbacks}")


if __name__ == "__main__":
    main()
