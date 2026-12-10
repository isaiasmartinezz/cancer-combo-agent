"""Strong counts under every definition.

The purpose is to show the method ranking is stable across definitions, not an artefact of
the within-line primary. Headline paired differences, on seeds 0-2: SHELDON minus BO, each
agent arm minus BO, and SHELDON minus each agent arm.

Writes runs/analysis/definitions.csv and definitions_paired.csv. Offline.
Usage: python -m scripts.analyze_definitions
"""
import glob
import re
from pathlib import Path

import pandas as pd

from ccagent.evaluation import visible_truth
from ccagent.strong import DEFINITIONS, strong_labels
from scripts.poster_analyses import METHODS, SHARED_SEEDS

OUT = Path("runs/analysis")
COMPARISONS = (
    ("SHELDON", "Bayesian optimization"),
    ("Agent + literature", "Bayesian optimization"),
    ("Agent, no literature", "Bayesian optimization"),
    ("SHELDON", "Agent + literature"),
    ("SHELDON", "Agent, no literature"),
)


def load_picks() -> dict[str, dict[int, pd.Series]]:
    picks = {}
    for name, (pattern, _, _) in METHODS.items():
        found = {}
        for path in sorted(glob.glob(pattern.format(seed="*"))):
            match = re.search(r"seed(\d+)\.csv$", path)
            if match:
                found[int(match.group(1))] = pd.read_csv(path, usecols=["exp_id"])["exp_id"]
        if found:
            picks[name] = found
    return picks


def definition_counts(picks: dict[str, dict[int, pd.Series]], truth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for definition in DEFINITIONS:
        labels, _ = strong_labels(truth, definition)
        for method, seeds in picks.items():
            for seed, exp_ids in sorted(seeds.items()):
                strong = int(exp_ids.map(labels).fillna(False).astype(bool).sum())
                rows.append({"method": method, "seed": seed, "definition": definition,
                             "strong": strong})
    return pd.DataFrame(rows)


def paired(counts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for definition in DEFINITIONS:
        sub = counts[counts["definition"] == definition]
        wide = sub[sub["seed"].isin(SHARED_SEEDS)].pivot(index="seed", columns="method",
                                                         values="strong")
        for left, right in COMPARISONS:
            if left not in wide.columns or right not in wide.columns:
                continue
            difference = (wide[left] - wide[right]).dropna()
            rows.append({"definition": definition, "comparison": f"{left} - {right}",
                         "per_seed": [int(value) for value in difference.to_numpy()],
                         "mean": round(float(difference.mean()), 1)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    counts = definition_counts(load_picks(), visible_truth())
    pairs = paired(counts)
    counts.to_csv(OUT / "definitions.csv", index=False)
    pairs.to_csv(OUT / "definitions_paired.csv", index=False)
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
