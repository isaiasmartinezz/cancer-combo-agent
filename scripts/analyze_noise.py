"""Are the per-seed strong counts robust to assay noise, given only a few seeds?

Each draw resamples every visible experiment's synergy and inhibition from a normal
centred on the measured mean with the stored replicate SD (a missing SD counts as 0),
rebuilds the primary strong labels on that whole pool, and recounts each saved run's
picks. The cutoffs are defined on the whole pool, so the labels move together; resampling
only the picked rows would miss that.

Writes runs/analysis/noise_band.csv (mean and 2.5/97.5 percentiles; `point` is the count
on the measured values) and fig_noise_band.png. LLM and SHELDON use seeds 0-2; numeric
baselines use seeds 0-9. The pooled row is the mean across those seeds, per draw.
DRAWS=1000, seed 2026. Offline.
Usage: python -m scripts.analyze_noise
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ccagent.heldout_eval import NULL_SEED  # noqa: E402
from ccagent.lab import DATA, read_heldout  # noqa: E402
from ccagent.strong import PRIMARY, strong_labels  # noqa: E402
from scripts.poster_analyses import METHODS  # noqa: E402

OUT = Path("runs/analysis")
DRAWS = 1000
LLM = {"SHELDON", "Agent + literature", "Agent, no literature"}


def load_visible() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    table = pd.read_csv(DATA)
    table = table[~table["cell_line"].isin(read_heldout())].set_index("exp_id")
    truth = pd.DataFrame({"cell_line": table["cell_line"].to_numpy(),
                          "synergy": table["synergy_loewe"].to_numpy(float),
                          "inhibition": table["inhibition"].to_numpy(float)}, index=table.index)
    synergy_sd = table["synergy_loewe_sd"].fillna(0.0).to_numpy(float)
    inhibition_sd = table["inhibition_sd"].fillna(0.0).to_numpy(float)
    return truth, synergy_sd, inhibition_sd


def load_picks() -> dict[str, dict[int, np.ndarray]]:
    runs = {}
    for name, (pattern, _, _) in METHODS.items():
        wanted = range(3) if name in LLM else range(10)
        found = {}
        for seed in wanted:
            path = Path(pattern.format(seed=seed))
            if path.exists():
                found[seed] = pd.read_csv(path, usecols=["exp_id"])["exp_id"].to_numpy()
        if found:
            runs[name] = found
    return runs


def resampled_counts(truth: pd.DataFrame, synergy_sd: np.ndarray, inhibition_sd: np.ndarray,
                     picks: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """Strong-find counts for one run under `draws` resamples of the whole truth."""
    pos = truth.index.get_indexer(picks)
    if (pos < 0).any():
        missing = list(np.asarray(picks)[pos < 0][:5])
        raise KeyError(f"picks not in truth: {missing}")
    synergy = truth["synergy"].to_numpy(float)
    inhibition = truth["inhibition"].to_numpy(float)
    cell_line = truth["cell_line"].to_numpy()
    rng = np.random.default_rng(seed)
    counts = np.empty(draws, dtype=int)
    for draw in range(draws):
        frame = pd.DataFrame({"cell_line": cell_line,
                              "synergy": rng.normal(synergy, synergy_sd),
                              "inhibition": rng.normal(inhibition, inhibition_sd)},
                             index=truth.index)
        labels, _ = strong_labels(frame, PRIMARY)
        counts[draw] = int(labels.to_numpy()[pos].sum())
    return counts


def _row(method: str, seed, draws: np.ndarray, point: float) -> dict:
    return {"method": method, "seed": seed,
            "mean": round(float(draws.mean()), 2),
            "low": round(float(np.percentile(draws, 2.5)), 2),
            "high": round(float(np.percentile(draws, 97.5)), 2),
            "point": round(float(point), 2) if isinstance(seed, str) else int(point)}


def noise_band(truth: pd.DataFrame, synergy_sd: np.ndarray, inhibition_sd: np.ndarray,
               runs: dict[str, dict[int, np.ndarray]], draws: int = DRAWS,
               seed: int = NULL_SEED) -> pd.DataFrame:
    """One RNG, advanced once per draw, shared by every method."""
    point_labels, _ = strong_labels(truth, PRIMARY)
    point_flags = point_labels.to_numpy()
    positions = {}
    for method, seeds in runs.items():
        for run_seed, picks in seeds.items():
            pos = truth.index.get_indexer(picks)
            if (pos < 0).any():
                missing = list(np.asarray(picks)[pos < 0][:5])
                raise KeyError(f"{method} seed {run_seed} picks not in truth: {missing}")
            positions[(method, run_seed)] = pos
    totals = {key: np.empty(draws, dtype=int) for key in positions}
    points = {key: int(point_flags[pos].sum()) for key, pos in positions.items()}
    synergy = truth["synergy"].to_numpy(float)
    inhibition = truth["inhibition"].to_numpy(float)
    cell_line = truth["cell_line"].to_numpy()
    rng = np.random.default_rng(seed)
    for draw in range(draws):
        frame = pd.DataFrame({"cell_line": cell_line,
                              "synergy": rng.normal(synergy, synergy_sd),
                              "inhibition": rng.normal(inhibition, inhibition_sd)},
                             index=truth.index)
        labels, _ = strong_labels(frame, PRIMARY)
        flags = labels.to_numpy()
        for key, pos in positions.items():
            totals[key][draw] = int(flags[pos].sum())

    rows, by_method = [], {}
    for (method, run_seed), counts in totals.items():
        by_method.setdefault(method, {})[run_seed] = counts
        rows.append(_row(method, run_seed, counts, points[(method, run_seed)]))
    for method, seeds in by_method.items():
        stacked = np.vstack([seeds[s] for s in sorted(seeds)])
        point = float(np.mean([points[(method, s)] for s in seeds]))
        rows.append(_row(method, "pooled", stacked.mean(axis=0), point))
    return pd.DataFrame(rows)


def plot_band(table: pd.DataFrame) -> None:
    pooled = table[table["seed"].astype(str) == "pooled"].copy()
    order = [name for name in METHODS if name in set(pooled["method"])]
    pooled = pooled.set_index("method").loc[order]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    y = np.arange(len(pooled))
    point = pooled["point"].to_numpy(float)
    low = np.maximum(0, point - pooled["low"].to_numpy(float))
    high = np.maximum(0, pooled["high"].to_numpy(float) - point)
    ax.barh(y, point, color="#52514e", xerr=[low, high],
            error_kw={"ecolor": "#eb6834", "capsize": 3, "lw": 1})
    ax.set_yticks(y, order)
    ax.set_xlabel("Strong combinations (seeds pooled)")
    ax.set_title("Assay-noise band around the headline strong count\n"
                 "bar: measured count; whiskers: 2.5–97.5% under replicate noise",
                 loc="left", fontsize=11)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_noise_band.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    truth, synergy_sd, inhibition_sd = load_visible()
    table = noise_band(truth, synergy_sd, inhibition_sd, load_picks())
    table.to_csv(OUT / "noise_band.csv", index=False)
    plot_band(table)
    pooled = table[table["seed"].astype(str) == "pooled"]
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
