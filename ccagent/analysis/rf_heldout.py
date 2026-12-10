"""A random-forest held-out baseline for one saved run.

The forest sees the same 250 results the method saw. It is given every cell line, including
the held-out ones, so those lines still have tissue and genetics features; their identity
columns never appear in the training rows. For one prediction it names the same number of
held-out lines the method named, by mean predicted joint score over the pairs that
prediction covers.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ccagent.heldout_eval import covers, score
from ccagent.model import ResponseModel
from ccagent.targets import with_target

LINES = Path("data/processed/cell_lines.csv")


def load_lines(path: Path = LINES) -> tuple[list[str], dict[str, str]]:
    """Every cell line and its tissue, held-out lines included."""
    table = pd.read_csv(path)
    lines = table["cell_line"].tolist()
    tissue = dict(zip(lines, table["tissue"], strict=True))
    return lines, tissue


def fit_model(log: pd.DataFrame, seed: int, lines: list[str], tissue: dict[str, str]):
    """Fit on the run log. The same fit serves every prediction of the run."""
    model = ResponseModel(cell_lines=lines, tissue=tissue, with_genetics=True, seed=seed)
    return model.fit(with_target(log, "joint"), "joint")


def rf_named_lines(model, drugs, n_named: int, truth: pd.DataFrame) -> list[str]:
    """The n_named held-out lines with the highest mean predicted score on covered pairs."""
    sub = truth.reset_index()
    mask = [covers(drugs, a, b) for a, b in zip(sub["drug_a"], sub["drug_b"], strict=True)]
    candidates = sub.loc[mask, ["exp_id", "drug_a", "drug_b", "cell_line"]]
    if candidates.empty or n_named <= 0:
        return []
    mean, _ = model.predict(candidates)
    per_line = candidates.assign(_pred=mean).groupby("cell_line")["_pred"].mean()
    lines = sorted(truth["cell_line"].unique())
    scores = per_line.reindex(lines).to_numpy(dtype=float)
    scores = np.where(np.isnan(scores), -np.inf, scores)
    order = np.argsort(-scores, kind="stable")
    return [lines[i] for i in order[:n_named]]


def prediction_gaps(log: pd.DataFrame, drugs, named, truth: pd.DataFrame, seed: int,
                    lines: list[str], tissue: dict[str, str]) -> tuple[float, float] | None:
    """(LLM gap, RF gap) for one prediction, or None when it names no scorable lines."""
    llm = score(drugs, named, truth)
    if llm is None:
        return None
    model = fit_model(log, seed, lines, tissue)
    rf = score(drugs, rf_named_lines(model, drugs, llm.n_named, truth), truth)
    if rf is None:
        return None
    return llm.gap, rf.gap


def run_gaps(log: pd.DataFrame, predictions: list[dict], truth: pd.DataFrame, seed: int,
             lines: list[str], tissue: dict[str, str]) -> list[tuple[float, float]]:
    """Fit once, then (LLM gap, RF gap) for every prediction that names a line."""
    pending = []
    for prediction in predictions:
        named = prediction.get("predicted_responders") or []
        if not named:
            continue
        if score(prediction["drugs"], named, truth) is not None:
            pending.append(prediction)
    if not pending:
        return []
    model = fit_model(log, seed, lines, tissue)
    gaps = []
    for prediction in pending:
        named = prediction["predicted_responders"]
        llm = score(prediction["drugs"], named, truth)
        rf = score(prediction["drugs"], rf_named_lines(model, prediction["drugs"], llm.n_named,
                                                       truth), truth)
        gaps.append((llm.gap, rf.gap))
    return gaps
