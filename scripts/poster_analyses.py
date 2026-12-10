"""Offline analyses for the poster: no model calls, only the saved runs.

Writes to runs/analysis/ (CSV tables) and figures/ (poster figures):
  discovery_curves.csv, figures/poster_discovery_curves.png
      cumulative strong finds after each experiment, per method and seed; the figure shows the
      mean over the seeds every method shares (0-2) with the per-seed range as a band
  summary_by_method.csv
      strong finds per seed on the primary (within-line) and pooled definitions, plus cost,
      model calls and wall time for the language-model methods
  paired_differences.csv
      per-seed differences on the shared seeds and a bootstrap interval over seeds
  famous_obscure.csv
      picks and strong-hit rate by pair familiarity (famous / mixed / obscure; ccagent/familiarity)
  robustness_no_duplicates.csv
      the strong count with the 315 twice-screened experiments removed from both the labels and
      the picks (decision log, Nov 25)
Usage: python -m scripts.poster_analyses
"""
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ccagent import familiarity  # noqa: E402
from ccagent.evaluation import visible_truth  # noqa: E402
from ccagent.lab import DATA  # noqa: E402
from ccagent.strong import PRIMARY, strong_labels  # noqa: E402

OUT, FIG = Path("runs/analysis"), Path("figures")
SHARED_SEEDS = [0, 1, 2]
BOOT, BOOT_SEED = 10_000, 2026
METHODS = {  # name: (file pattern with {seed}, colour, line style)
    "SHELDON": ("runs/sheldon/sheldon_joint_seed{seed}.csv", "#eb6834", "-"),
    "Agent + literature": ("runs/agent/agent_real_none_joint_seed{seed}.csv", "#2a78d6", "-"),
    "Agent, no literature": ("runs/agent/agent_real_no_literature_joint_seed{seed}.csv",
                             "#1baf7a", "-"),
    "Bayesian optimization": ("runs/baselines/bo_joint_seed{seed}.csv", "#52514e", "--"),
    "Random from shortlist": ("runs/baselines/shortlist_random_joint_seed{seed}.csv",
                              "#9a9992", "--"),
    "Random": ("runs/baselines/random_joint_seed{seed}.csv", "#c3c2b7", ":"),
    "Greedy (k=0)": ("runs/baselines/bo_greedy_joint_seed{seed}.csv", "#c47b2b", "--"),
    "Uncertainty": ("runs/baselines/uncertainty_joint_seed{seed}.csv", "#d4537e", "-."),
}
LLM_RUN_IDS = {"SHELDON": "sheldon_joint_seed{seed}",
               "Agent + literature": "agent_real_none_joint_seed{seed}",
               "Agent, no literature": "agent_real_no_literature_joint_seed{seed}"}
PAIRS = [("Agent + literature", "Bayesian optimization"),
         ("Agent, no literature", "Bayesian optimization"),
         ("SHELDON", "Bayesian optimization"),
         ("Agent + literature", "Agent, no literature"),
         ("SHELDON", "Agent + literature"),
         ("SHELDON", "Agent, no literature"),
         ("Agent + literature", "Random from shortlist"),
         # Explore/exploit trio: Greedy (k=0) / UCB (Bayesian optimization) / Uncertainty.
         ("Greedy (k=0)", "Bayesian optimization"),
         ("Uncertainty", "Bayesian optimization"),
         ("Greedy (k=0)", "Uncertainty")]


def load_runs() -> dict[str, dict[int, pd.DataFrame]]:
    truth = visible_truth()
    labels = {d: strong_labels(truth, d)[0] for d in (PRIMARY, "joint")}
    runs = {}
    for name, (pattern, _, _) in METHODS.items():
        runs[name] = {}
        for f in sorted(glob.glob(pattern.format(seed="*"))):
            m = re.search(r"seed(\d+)\.csv$", f)
            if not m:
                continue
            log = pd.read_csv(f)
            log["strong"] = log["exp_id"].map(labels[PRIMARY]).astype(bool)
            log["strong_pooled"] = log["exp_id"].map(labels["joint"]).astype(bool)
            runs[name][int(m.group(1))] = log
    return runs


def discovery_curves(runs) -> pd.DataFrame:
    rows = []
    for name, seeds in runs.items():
        for seed, log in seeds.items():
            cum = log["strong"].cumsum().to_numpy()
            rows += [{"method": name, "seed": seed, "experiments": i + 1, "strong": int(c)}
                     for i, c in enumerate(cum)]
    return pd.DataFrame(rows)


def plot_curves(curves: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    shared = curves[curves["seed"].isin(SHARED_SEEDS)]
    for name, (_, colour, style) in METHODS.items():
        sub = shared[shared["method"] == name].pivot(index="experiments", columns="seed",
                                                     values="strong")
        if sub.shape[1] < len(SHARED_SEEDS):
            continue
        x, mean = sub.index.to_numpy(), sub.mean(axis=1).to_numpy()
        ax.plot(x, mean, color=colour, lw=2.4, ls=style)
        finals = sub.iloc[-1].to_numpy()
        ax.annotate(f"{name}  {mean[-1]:.0f}  ({finals.min():.0f}–{finals.max():.0f})",
                    (x[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10, color="#0b0b0b", annotation_clip=False)
    ax.set_xlim(0, 250)
    ax.set_ylim(0, None)
    ax.set_xlabel("Experiments used")
    ax.set_ylabel("Strong combinations found")
    ax.set_title("Strong combinations found as the budget is spent\n"
                 "mean over seeds 0-2; seed range in brackets", loc="left", fontsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0")
    ax.set_axisbelow(True)
    fig.subplots_adjust(right=0.66)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "poster_discovery_curves.png", facecolor="white")
    plt.close(fig)


def spend_by_run() -> dict[str, dict]:
    """Ledger cost and calls per run id, from the spend logs."""
    by_run: dict[str, list] = {}
    for f in ("runs/llm_spend.jsonl", "runs/llm_spend_key2.jsonl"):
        if not Path(f).exists():
            continue
        for line in open(f):
            r = json.loads(line)
            by_run.setdefault(r.get("run_id", ""), []).append(r)
    out = {}
    for run, rows in by_run.items():
        out[run] = {"cost": sum(r.get("cost_usd") or 0 for r in rows), "calls": len(rows)}
    return out


def sheldon_usage(seed: int) -> dict:
    s = glob.glob(f"runs/sheldon/sheldon_runs/*__seed{seed}__*/summary.json")
    if not s:
        return {}
    summary = json.load(open(s[0]))
    usage = summary.get("usage", {})
    return {"calls": usage.get("calls"), "sheldon_estimate": usage.get("cost_usd")}


def agent_calls(name: str, seed: int) -> dict:
    f = METHODS[name][0].format(seed=seed).replace(".csv", "_calls.jsonl")
    calls = [json.loads(line) for line in open(f)]
    return {"calls": len(calls), "cost": sum(c.get("cost_usd") or 0 for c in calls)}


def summary_table(runs) -> pd.DataFrame:
    spend = spend_by_run()
    rows = []
    for name, seeds in runs.items():
        for seed, log in sorted(seeds.items()):
            row = {"method": name, "seed": seed, "strong": int(log["strong"].sum()),
                   "strong_pooled": int(log["strong_pooled"].sum()),
                   "distinct_pairs": log.groupby(["drug_a", "drug_b"]).ngroups}
            if name.startswith("Agent"):
                row.update({f"model_{k}": v for k, v in agent_calls(name, seed).items()})
            elif name == "SHELDON":
                u, s = sheldon_usage(seed), spend.get(LLM_RUN_IDS[name].format(seed=seed), {})
                row.update({"model_calls": u.get("calls"), "model_cost": s.get("cost"),
                            "model_cost_sheldon_estimate": u.get("sheldon_estimate")})
            rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(table: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for column in ("strong", "strong_pooled"):
        wide = table[table["seed"].isin(SHARED_SEEDS)].pivot(index="seed", columns="method",
                                                             values=column)
        for a, b in PAIRS:
            if a not in wide.columns or b not in wide.columns:
                continue
            d = (wide[a] - wide[b]).dropna().to_numpy(dtype=float)
            if len(d) == 0:
                continue
            boot = rng.choice(d, size=(BOOT, len(d)), replace=True).mean(axis=1)
            rows.append({"definition": "within-line" if column == "strong" else "pooled",
                         "comparison": f"{a} - {b}", "per_seed": list(d.astype(int)),
                         "mean": round(d.mean(), 1), "wins": int((d > 0).sum()),
                         "n_seeds": len(d),
                         "boot_low": round(float(np.percentile(boot, 2.5)), 1),
                         "boot_high": round(float(np.percentile(boot, 97.5)), 1)})
    return pd.DataFrame(rows)


def famous_obscure(runs) -> pd.DataFrame:
    famous = familiarity.famous(familiarity.load())
    rows = []
    for name, seeds in runs.items():
        picks = pd.concat([log.assign(seed=s) for s, log in seeds.items()
                           if s in SHARED_SEEDS])
        picks = picks[picks["round"] > 0]  # the shared first batch is not the method's choice
        picks["group"] = [familiarity.pair_group(a, b, famous)
                          for a, b in zip(picks["drug_a"], picks["drug_b"], strict=True)]
        for group in familiarity.GROUPS:
            g = picks[picks["group"] == group]
            rows.append({"method": name, "group": group, "picks": len(g),
                         "share_of_picks": round(len(g) / len(picks), 3),
                         "strong": int(g["strong"].sum()),
                         "hit_rate": round(g["strong"].mean(), 3) if len(g) else None})
    screen = visible_truth()
    screen["strong"] = strong_labels(screen, PRIMARY)[0]
    screen["group"] = [familiarity.pair_group(a, b, famous)
                       for a, b in zip(screen["drug_a"], screen["drug_b"], strict=True)]
    for group in familiarity.GROUPS:
        g = screen[screen["group"] == group]
        rows.append({"method": "Whole screen", "group": group, "picks": len(g),
                     "share_of_picks": round(len(g) / len(screen), 3),
                     "strong": int(g["strong"].sum()), "hit_rate": round(g["strong"].mean(), 3)})
    return pd.DataFrame(rows)


def robustness(runs) -> pd.DataFrame:
    data = pd.read_csv(DATA).set_index("exp_id")
    duplicate = set(data.index[data["duplicate_screen"]])
    truth = visible_truth()
    kept = truth[~truth.index.isin(duplicate)]
    labels = strong_labels(kept, PRIMARY)[0]
    rows = []
    for name, seeds in runs.items():
        for seed, log in sorted(seeds.items()):
            if seed not in SHARED_SEEDS:
                continue
            clean = log[~log["exp_id"].isin(duplicate)]
            rows.append({"method": name, "seed": seed, "strong": int(log["strong"].sum()),
                         "picks_screened_twice": int(len(log) - len(clean)),
                         "strong_without_them": int(clean["exp_id"].map(labels).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    curves = discovery_curves(runs)
    curves.to_csv(OUT / "discovery_curves.csv", index=False)
    plot_curves(curves)
    table = summary_table(runs)
    table.to_csv(OUT / "summary_by_method.csv", index=False)
    paired = paired_differences(table)
    paired.to_csv(OUT / "paired_differences.csv", index=False)
    fame = famous_obscure(runs)
    fame.to_csv(OUT / "famous_obscure.csv", index=False)
    robust = robustness(runs)
    robust.to_csv(OUT / "robustness_no_duplicates.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        shared = table[table["seed"].isin(SHARED_SEEDS)]
        print(shared.groupby("method")[["strong", "strong_pooled"]].agg(["mean", list]))
        print(paired.to_string(index=False))
        print(fame.pivot(index="method", columns="group", values="hit_rate"))
        print(robust.groupby("method")[["strong", "strong_without_them"]].agg(list))


if __name__ == "__main__":
    main()
