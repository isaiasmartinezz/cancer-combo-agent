"""Does a held-out prediction beat a random forest given the same 250 results?

For each saved prediction that names at least one held-out line, a random forest is fit on
that run's 250 experiments and asked to name the same number of lines. The forest is given
all 39 lines, so held-out lines have tissue and genetics; their identity columns are never
in the training rows. LLM gap > RF gap means the hypotheses carry information beyond the
data; LLM gap ≈ RF gap means they predict about as well as a statistical model. Both are
honest, reportable outcomes.

Writes runs/analysis/heldout_rf_baseline.csv. Offline; no language-model calls.
Usage: python -m scripts.analyze_rf_heldout
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ccagent.analysis.rf_heldout import load_lines, run_gaps
from ccagent.heldout_eval import heldout_truth

OUT = Path("runs/analysis/heldout_rf_baseline.csv")
SEEDS = (0, 1, 2)
RUNS = (
    ("with literature", "runs/agent/agent_real_none_joint_seed{seed}.csv",
     "runs/agent/agent_real_none_joint_seed{seed}_heldout_predictions.json"),
    ("without literature", "runs/agent/agent_real_no_literature_joint_seed{seed}.csv",
     "runs/agent/agent_real_no_literature_joint_seed{seed}_heldout_predictions.json"),
    ("SHELDON", "runs/sheldon/sheldon_joint_seed{seed}.csv",
     "runs/sheldon/sheldon_real_joint_seed{seed}_heldout_predictions.json"),
)


def main() -> None:
    truth = heldout_truth()
    lines, tissue = load_lines()
    rows = []
    for arm, log_pattern, pred_pattern in RUNS:
        for seed in SEEDS:
            log = pd.read_csv(log_pattern.format(seed=seed))
            predictions = json.loads(Path(pred_pattern.format(seed=seed)).read_text())
            predictions = predictions["predictions"] or []
            gaps = run_gaps(log, predictions, truth, seed, lines, tissue)
            if not gaps:
                rows.append({"arm": arm, "seed": seed, "mean_llm_gap": None,
                             "mean_rf_gap": None, "share_llm_beats_rf": None, "n_tested": 0})
                continue
            llm = np.array([gap[0] for gap in gaps])
            rf = np.array([gap[1] for gap in gaps])
            rows.append({"arm": arm, "seed": seed,
                         "mean_llm_gap": round(float(llm.mean()), 4),
                         "mean_rf_gap": round(float(rf.mean()), 4),
                         "share_llm_beats_rf": round(float((llm > rf).mean()), 3),
                         "n_tested": len(gaps)})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
