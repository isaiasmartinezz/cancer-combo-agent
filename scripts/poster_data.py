"""Collect every number the poster shows into poster/data.js, straight from the saved runs and
analysis tables, so no figure on the poster is typed by hand. Offline; no model calls.

Run scripts/score_heldout.py, scripts/poster_analyses.py, scripts/analyze_attribution.py and
scripts/analyze_literature.py first. Reads runs/ and
runs/analysis/; writes poster/data.js (loaded by poster/poster.html).
Usage: python -m scripts.poster_data
"""
import glob
import json
import re
from pathlib import Path

import pandas as pd

from ccagent.evaluation import visible_truth
from ccagent.strong import PRIMARY, strong_labels

ANALYSIS, OUT = Path("runs/analysis"), Path("poster/data.js")
SHARED = [0, 1, 2]
RUNS = {
    "SHELDON": "runs/sheldon/sheldon_joint_seed*.csv",
    "Agent + literature": "runs/agent/agent_real_none_joint_seed*.csv",
    "Agent, no literature": "runs/agent/agent_real_no_literature_joint_seed*.csv",
    "Bayesian optimization": "runs/baselines/bo_joint_seed*.csv",
    "Random from shortlist": "runs/baselines/shortlist_random_joint_seed*.csv",
    "Uncertainty sampling": "runs/baselines/uncertainty_joint_seed*.csv",
    "Random": "runs/baselines/random_joint_seed*.csv",
}
HELDOUT_NAMES = {"with literature": "Agent + literature",
                 "without literature": "Agent, no literature", "SHELDON": "SHELDON"}


def strong_by_seed() -> dict:
    labels = strong_labels(visible_truth(), PRIMARY)[0]
    out = {}
    for name, pattern in RUNS.items():
        seeds = {}
        for f in sorted(glob.glob(pattern)):
            m = re.search(r"seed(\d+)\.csv$", f)
            if m:
                seeds[int(m.group(1))] = int(pd.read_csv(f)["exp_id"].map(labels).sum())
        out[name] = {"shared": [seeds[s] for s in SHARED],
                     "all_mean": round(sum(seeds.values()) / len(seeds), 1),
                     "n_seeds": len(seeds)}
    return out


def curves() -> dict:
    table = pd.read_csv(ANALYSIS / "discovery_curves.csv")
    table = table[table["seed"].isin(SHARED)]
    mean = table.groupby(["method", "experiments"])["strong"].mean().unstack(0)
    return {name: [round(v, 2) for v in mean[name]] for name in mean.columns}


def heldout() -> list:
    table = pd.read_csv(ANALYSIS / "heldout_scores.csv")
    pooled = table[(table["seed"] == "pooled") & (~table["dedupe"])]
    return [{"method": HELDOUT_NAMES[r.arm], "gap": round(100 * r.mean_gap + 1e-9, 1),
             "p": float(r.p_value), "tested": int(r.tested),
             "positive": round(100 * r.share_positive)} for r in pooled.itertuples()]


def fame() -> dict:
    table = pd.read_csv(ANALYSIS / "famous_obscure.csv")
    return {m: {r.group: {"hit": round(100 * r.hit_rate, 1),
                          "share": round(100 * r.share_of_picks)}
                for r in g.itertuples()} for m, g in table.groupby("method")}


def robustness() -> dict:
    table = pd.read_csv(ANALYSIS / "robustness_no_duplicates.csv")
    g = table.groupby("method")[["strong", "strong_without_them", "picks_screened_twice"]]
    return {m: {"all": round(r["strong"], 1), "without": round(r["strong_without_them"], 1),
                "picked": int(table[table["method"] == m]["picks_screened_twice"].sum()),
                "without_by_seed": [int(v) for v in table[table["method"] == m]
                                    .sort_values("seed")["strong_without_them"]]}
            for m, r in g.mean().iterrows()}


def attribution() -> dict:
    """Picks against BO's batch in the same state (scripts/analyze_attribution.py), mean of the
    shared seeds."""
    table = pd.read_csv(ANALYSIS / "attribution_summary.csv")
    cols = ["hits", "bo_hits", "added", "displaced", "net", "mean_overlap"]
    return {m: {**{c: round(float(g[c].mean()), 2) for c in cols},
                "net_by_seed": [int(v) for v in g.sort_values("seed")["net"]]}
            for m, g in table[table["seed"].isin(SHARED)].groupby("method")}


def literature() -> dict:
    """Paper-backed picks of the agent with literature against its other picks
    (scripts/analyze_literature.py), pooled over the shared seeds."""
    f = pd.read_csv(ANALYSIS / "literature_funnel.csv")
    f = f[(f["method"] == "Agent + literature") & f["seed"].isin(SHARED)].sum(numeric_only=True)
    other = f["picks"] - f["literature_picks"]
    return {"share_picks": round(100 * f["literature_picks"] / f["picks"]),
            "share_hypotheses": round(100 * f["paper_backed_hypotheses"] / f["hypotheses"]),
            "rate_literature": round(100 * f["strong_among_literature"] / f["literature_picks"]),
            "rate_other": round(100 * f["strong_among_other"] / other)}


def main() -> None:
    truth = visible_truth()
    data = {"strong": strong_by_seed(), "curves": curves(), "heldout": heldout(),
            "fame": fame(), "robust": robustness(), "attribution": attribution(),
            "literature": literature(),
            "screen": {"experiments": len(truth),
                       "strong": int(strong_labels(truth, PRIMARY)[0].sum())}}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.POSTER = " + json.dumps(data) + ";\n")
    print(json.dumps({k: v for k, v in data.items() if k != "curves"}, indent=1))


if __name__ == "__main__":
    main()
