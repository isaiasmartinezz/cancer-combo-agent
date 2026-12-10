"""Scoring held-out predictions: does a mechanism point at the right untested cell lines?

Each prediction names a hypothesis's drugs and the held-out lines it says should respond (at
most 5 of the 10). Every drug pair in the screen was run in all 10 held-out lines, so each
prediction is tested inside its own pairs, which removes how good the pair is in general:

  value      an experiment's within-line score: the smaller of its synergy and inhibition
             percentiles, both ranked within its own held-out line (the primary "strong"
             definition's ranking, kept continuous)
  gap        mean value in the predicted lines minus mean value in the other held-out lines,
             over the pairs the hypothesis covers (Hypothesis.covers: one drug = any pair with
             it; two drugs = that pair). Positive means the prediction pointed the right way.
  strong     the same comparison on the primary strong label, computed over held-out lines only
  null       the same number of lines chosen at random for each prediction, NULL_DRAWS times;
             p = share of draws whose mean gap is at least the observed one (one-sided)
  shared     the same p-value when each draw uses one permutation of the lines for every
             prediction in the run (null_gaps_shared). Computed per seed, not pooled.

A prediction with no lines named is a "no fit" answer and is counted but not tested. Two
predictions with the same pairs and the same lines (common for SHELDON, whose hypotheses
overlap) are scored once in the deduplicated row.
Evaluation only: nothing here is shown to any method.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ccagent.lab import DATA, HELDOUT, SYNERGY, read_heldout
from ccagent.strong import PRIMARY, strong_labels

NULL_DRAWS = 10_000
NULL_SEED = 2026


def heldout_truth(data: Path = DATA, heldout: Path = HELDOUT) -> pd.DataFrame:
    table = pd.read_csv(data)
    table = table[table["cell_line"].isin(read_heldout(heldout))].rename(
        columns={SYNERGY: "synergy"}).set_index("exp_id")
    table = table[["drug_a", "drug_b", "cell_line", "synergy", "inhibition"]].copy()
    pct = table.groupby("cell_line")[["synergy", "inhibition"]].rank(pct=True)
    table["value"] = np.minimum(pct["synergy"], pct["inhibition"])
    table["strong"] = strong_labels(table, PRIMARY)[0].astype(float)
    return table


def covers(drugs, drug_a: str, drug_b: str) -> bool:
    """Hypothesis.covers, for a plain list of drugs."""
    drugs = set(drugs)
    if len(drugs) == 1:
        return drug_a in drugs or drug_b in drugs
    return {drug_a, drug_b} <= drugs


@dataclass
class Scored:
    n_pairs: int
    n_named: int
    gap: float
    strong_named: float
    strong_other: float
    line_values: np.ndarray  # mean value per held-out line (sorted line order), for the null


def score(drugs, named, truth: pd.DataFrame) -> Scored | None:
    """None when the prediction names no lines, or its drugs cover no pair."""
    lines = sorted(truth["cell_line"].unique())
    named = set(named)
    if not named:
        return None
    if bad := named - set(lines):
        raise ValueError(f"not held-out lines: {sorted(bad)}")
    mask = [covers(drugs, a, b) for a, b in zip(truth["drug_a"], truth["drug_b"], strict=True)]
    sub = truth[mask]
    if sub.empty:
        return None
    by_line = sub.groupby("cell_line")[["value", "strong"]].mean().reindex(lines)
    is_named = by_line.index.isin(named)
    return Scored(
        n_pairs=int(sub.groupby(["drug_a", "drug_b"]).ngroups), n_named=len(named),
        gap=float(by_line["value"][is_named].mean() - by_line["value"][~is_named].mean()),
        strong_named=float(by_line["strong"][is_named].mean()),
        strong_other=float(by_line["strong"][~is_named].mean()),
        line_values=by_line["value"].to_numpy())


def null_gaps(scored: list[Scored], draws: int = NULL_DRAWS, seed: int = NULL_SEED) -> np.ndarray:
    """Mean gap over the predictions when each one's lines are chosen at random."""
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for s in scored:
        n = len(s.line_values)
        picks = np.argsort(rng.random((draws, n)), axis=1)[:, :s.n_named]
        named = np.zeros((draws, n), dtype=bool)
        np.put_along_axis(named, picks, True, axis=1)
        v = s.line_values
        total += (named * v).sum(1) / s.n_named - (~named * v).sum(1) / (n - s.n_named)
    return total / max(len(scored), 1)


def null_gaps_shared(scored: list[Scored], draws: int = NULL_DRAWS,
                     seed: int = NULL_SEED) -> np.ndarray:
    """Mean gap when one permutation of the held-out lines is shared by every prediction.

    Each draw permutes line indices 0..n-1 once. Prediction s is named on the first
    s.n_named indices of that permutation. Average over the predictions in this run.
    Call it within one seed; do not pool predictions across seeds before shuffling.
    """
    if not scored:
        return np.zeros(draws)
    n = len(scored[0].line_values)
    if any(len(s.line_values) != n for s in scored):
        raise ValueError("shared null requires every prediction to use the same lines")
    rng = np.random.default_rng(seed)
    perm = np.argsort(rng.random((draws, n)), axis=1)
    total = np.zeros(draws)
    for s in scored:
        if not 0 < s.n_named < n:
            raise ValueError(f"n_named must be between 1 and {n - 1}, got {s.n_named}")
        named_sum = s.line_values[perm[:, :s.n_named]].sum(axis=1)
        total += named_sum / s.n_named - (s.line_values.sum() - named_sum) / (n - s.n_named)
    return total / len(scored)


def summarize(predictions: list[dict], truth: pd.DataFrame, dedupe: bool = False) -> dict:
    """predictions: dicts with drugs and predicted_responders, as the runs save them."""
    scored, seen, no_fit = [], set(), 0
    for p in predictions:
        if not p["predicted_responders"]:
            no_fit += 1
            continue
        key = (frozenset(p["drugs"]), frozenset(p["predicted_responders"]))
        if dedupe and key in seen:
            continue
        seen.add(key)
        if (s := score(p["drugs"], p["predicted_responders"], truth)) is not None:
            scored.append(s)
    out = {"predictions": len(predictions), "no_fit": no_fit, "tested": len(scored)}
    if not scored:
        return {**out, "mean_gap": None, "share_positive": None, "strong_named": None,
                "strong_other": None, "p_value": None}
    observed = float(np.mean([s.gap for s in scored]))
    null = null_gaps(scored)
    return {**out, "mean_gap": round(observed, 4),
            "share_positive": round(float(np.mean([s.gap > 0 for s in scored])), 3),
            "strong_named": round(float(np.mean([s.strong_named for s in scored])), 4),
            "strong_other": round(float(np.mean([s.strong_other for s in scored])), 4),
            "null_mean": round(float(null.mean()), 4),
            "p_value": round(float((np.sum(null >= observed) + 1) / (len(null) + 1)), 4)}


def summarize_shared(predictions: list[dict], truth: pd.DataFrame, dedupe: bool = False) -> dict:
    """Same as summarize, but the null is one shared line-permutation per draw."""
    scored, seen, no_fit = [], set(), 0
    for p in predictions:
        if not p["predicted_responders"]:
            no_fit += 1
            continue
        key = (frozenset(p["drugs"]), frozenset(p["predicted_responders"]))
        if dedupe and key in seen:
            continue
        seen.add(key)
        if (s := score(p["drugs"], p["predicted_responders"], truth)) is not None:
            scored.append(s)
    out = {"predictions": len(predictions), "no_fit": no_fit, "tested": len(scored)}
    if not scored:
        return {**out, "mean_gap": None, "share_positive": None, "strong_named": None,
                "strong_other": None, "p_value": None}
    observed = float(np.mean([s.gap for s in scored]))
    null = null_gaps_shared(scored)
    return {**out, "mean_gap": round(observed, 4),
            "share_positive": round(float(np.mean([s.gap > 0 for s in scored])), 3),
            "strong_named": round(float(np.mean([s.strong_named for s in scored])), 4),
            "strong_other": round(float(np.mean([s.strong_other for s in scored])), 4),
            "null_mean": round(float(null.mean()), 4),
            "p_value": round(float((np.sum(null >= observed) + 1) / (len(null) + 1)), 4)}
