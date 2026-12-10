"""Held-out refinements: a shared-shuffle null, and whether named lines carry the feature.

The shared shuffle draws one permutation of the held-out lines per draw and applies it to
every prediction of that seed. Seeds are not pooled before the shuffle: each seed is
shuffled on its own, and a seed-level mean of those results is reported beside them.

Writes runs/analysis/heldout_mechanisms.csv, responder_honesty.csv and
responder_honesty_sample.csv. Offline; no language-model calls.
Usage: python -m scripts.analyze_mechanisms
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ccagent.analysis.honesty import gene_vocabulary, label_rows, shares
from ccagent.heldout_eval import NULL_SEED, heldout_truth, summarize, summarize_shared

OUT = Path("runs/analysis")
SEEDS = (0, 1, 2)
ARMS = (
    ("with literature",
     "runs/agent/agent_real_none_joint_seed{seed}_heldout_predictions.json"),
    ("without literature",
     "runs/agent/agent_real_no_literature_joint_seed{seed}_heldout_predictions.json"),
    ("SHELDON", "runs/sheldon/sheldon_real_joint_seed{seed}_heldout_predictions.json"),
)


def _mean_row(arm: str, rows: list[dict]) -> dict:
    out: dict = {"arm": arm, "seed": "mean"}
    for key in ("tested", "mean_gap", "p_value", "p_value_shared", "honest_share"):
        values = [row[key] for row in rows if row[key] is not None]
        if not values:
            out[key] = None
        elif key == "tested":
            out[key] = round(float(np.mean(values)), 1)
        elif key == "honest_share":
            out[key] = round(float(np.mean(values)), 3)
        else:
            out[key] = round(float(np.mean(values)), 4)
    return out


def main() -> None:
    truth = heldout_truth()
    summaries = pd.read_csv("data/processed/cell_line_summaries.csv")
    summary_of = dict(zip(summaries["cell_line"], summaries["summary"], strict=True))
    meta = pd.read_csv("data/reference/cell_line_map.csv")
    genes = gene_vocabulary(summary_of.values())
    labelled: list[dict] = []
    mechanism_rows: list[dict] = []
    for arm, pattern in ARMS:
        arm_rows = []
        for seed in SEEDS:
            path = Path(pattern.format(seed=seed))
            predictions = json.loads(path.read_text())["predictions"] or []
            per_prediction = summarize(predictions, truth)
            shared = summarize_shared(predictions, truth)
            rows = label_rows(predictions, arm, seed, summary_of, meta, genes)
            labelled.extend(rows)
            row = {"arm": arm, "seed": seed, "tested": per_prediction["tested"],
                   "mean_gap": per_prediction["mean_gap"], "p_value": per_prediction["p_value"],
                   "p_value_shared": shared["p_value"],
                   "honest_share": shares([item["label"] for item in rows])["honest"]}
            arm_rows.append(row)
            mechanism_rows.append(row)
        mechanism_rows.append(_mean_row(arm, arm_rows))

    honesty_rows = []
    for arm, _ in ARMS:
        labels = [item["label"] for item in labelled if item["method"] == arm]
        honesty_rows.append({"method": arm, **shares(labels)})
    labelled_frame = pd.DataFrame(labelled)
    rng = np.random.default_rng(NULL_SEED)
    take = min(20, len(labelled_frame))
    sample = labelled_frame.iloc[rng.choice(len(labelled_frame), size=take, replace=False)]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mechanism_rows).to_csv(OUT / "heldout_mechanisms.csv", index=False)
    pd.DataFrame(honesty_rows).to_csv(OUT / "responder_honesty.csv", index=False)
    sample.to_csv(OUT / "responder_honesty_sample.csv", index=False)
    print(pd.DataFrame(mechanism_rows).to_string(index=False))
    print(pd.DataFrame(honesty_rows).to_string(index=False))


if __name__ == "__main__":
    main()
