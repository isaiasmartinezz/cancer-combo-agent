"""The literature funnel: what the agent with literature and SHELDON were shown or looked up, how
much of it reached hypotheses and picks, and whether literature-backed picks were strong more
often than other picks from the same part of the shortlist. Offline; reads saved runs only. See
ccagent/analysis/literature_use.py for the definitions.

Writes runs/analysis/literature_funnel.csv, literature_position_matched.csv,
sheldon_empty_literature.csv and fig_literature_funnel.png.
Usage: python -m scripts.analyze_literature
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ccagent import familiarity  # noqa: E402
from ccagent.analysis import literature_use, logs  # noqa: E402
from ccagent.evaluation import visible_truth  # noqa: E402
from ccagent.strong import PRIMARY, strong_labels  # noqa: E402

OUT = Path("runs/analysis")
SEEDS = [0, 1, 2]
ANNOTATIONS = Path("data/reference/drug_annotations.csv")
COLOURS = {"Agent + literature": "#2a78d6", "SHELDON": "#14996b"}


def plot(position: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200, sharey=True)
    for ax, (method, colour) in zip(axes, COLOURS.items(), strict=True):
        g = position[(position["method"] == method) & position["band"].str.startswith("rows")]
        x = range(len(g))
        ax.bar([i - 0.2 for i in x], 100 * g["rate_literature"].fillna(0), 0.4, color=colour,
               label="literature-backed picks")
        ax.bar([i + 0.2 for i in x], 100 * g["rate_other"].fillna(0), 0.4, color="#b9b8b1",
               label="other picks")
        for i, r in enumerate(g.itertuples()):
            ax.text(i - 0.2, 1, f"n={r.n_literature}", ha="center", fontsize=7, color="white")
            ax.text(i + 0.2, 1, f"n={r.n_other}", ha="center", fontsize=7)
        ax.set_xticks(list(x), g["band"])
        ax.set_title(method, loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("% of picks that were strong")
    fig.tight_layout()
    fig.savefig(OUT / "fig_literature_funnel.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    strong = strong_labels(visible_truth(), PRIMARY)[0].to_dict()
    valid = set(pd.read_csv(ANNOTATIONS)["drug_id"])
    rows, picks, empties = [], [], []
    for seed in SEEDS:
        row, table = literature_use.agent_funnel(seed, strong)
        rows.append(row)
        picks.append(table)
        row, table, empty = literature_use.sheldon_funnel(seed, strong, valid)
        rows.append(row)
        picks.append(table)
        empties += empty
    funnel = pd.DataFrame(rows).sort_values(["method", "seed"])
    position = literature_use.position_matched(pd.concat(picks))
    funnel.to_csv(OUT / "literature_funnel.csv", index=False)
    position.to_csv(OUT / "literature_position_matched.csv", index=False)
    pd.DataFrame(empties).to_csv(OUT / "sheldon_empty_literature.csv", index=False)
    plot(position)
    famous = familiarity.famous(familiarity.load())
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(funnel.dropna(axis=1, how="all").T.to_string())
        print(position.to_string(index=False))
    for method, arm in logs.AGENT_ARMS.items():
        drugs = [h["drugs"] for s in SEEDS for h in logs.agent_hypotheses(arm, s)]
        print(f"famous-drug share of hypothesis drug mentions, {method}: "
              f"{familiarity.famous_share(drugs, famous):.0%}")


if __name__ == "__main__":
    main()
