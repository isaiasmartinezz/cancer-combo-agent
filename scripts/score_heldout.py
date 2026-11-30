"""Score every saved held-out prediction file (ccagent/heldout_eval.py). Offline, no model calls.

Reads runs/agent/agent_real_<arm>_joint_seed<N>_heldout_predictions.json and
runs/sheldon/sheldon_real_joint_seed<N>_heldout_predictions.json. Writes
runs/analysis/heldout_scores.csv (one row per arm and seed, plus each arm pooled over its seeds,
with and without deduplication) and prints it.
Usage: python -m scripts.score_heldout
"""
import json
import re
from pathlib import Path

import pandas as pd

from ccagent.heldout_eval import heldout_truth, summarize

OUT = Path("runs/analysis/heldout_scores.csv")
PATTERN = "{}_real_*joint_seed*_heldout_predictions.json"
SOURCES = {"agent": Path("runs/agent").glob(PATTERN.format("agent")),
           "sheldon": Path("runs/sheldon").glob(PATTERN.format("sheldon"))}
ARM_NAMES = {"none": "with literature", "no_literature": "without literature",
             "no_critique": "no critique", "masked_names": "masked names"}


def load() -> list[tuple[str, int, list[dict]]]:
    runs = []
    for kind, files in SOURCES.items():
        for f in sorted(files):
            seed = int(re.search(r"seed(\d+)", f.name).group(1))
            arm = "SHELDON" if kind == "sheldon" else ARM_NAMES.get(
                re.match(r"agent_real_(.+)_joint_seed", f.name).group(1), f.name)
            predictions = json.loads(f.read_text())["predictions"]
            runs.append((arm, seed, predictions if predictions is not None else []))
    return runs


def main() -> None:
    truth, rows = heldout_truth(), []
    runs = load()
    for dedupe in (False, True):
        for arm, seed, preds in runs:
            rows.append({"arm": arm, "seed": seed, "dedupe": dedupe,
                         **summarize(preds, truth, dedupe)})
        for arm in sorted({r[0] for r in runs}):
            pooled = [p for a, _, preds in runs if a == arm for p in preds]
            rows.append({"arm": arm, "seed": "pooled", "dedupe": dedupe,
                         **summarize(pooled, truth, dedupe)})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
