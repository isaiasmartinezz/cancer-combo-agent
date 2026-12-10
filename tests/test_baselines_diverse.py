import numpy as np
import pandas as pd

from ccagent import baselines
from ccagent.baselines import MAX_PER_LINE, ModelChooser, make_baseline
from ccagent.shortlist import upper_confidence_bound
from tests.test_shortlist import CANDIDATES, FakeModel

HISTORY = pd.DataFrame({"cell_line": ["L0", "L1"], "synergy": [1.0, 2.0],
                        "inhibition": [3.0, 4.0]})
MEAN = np.linspace(-1, 1, len(CANDIDATES))
STD = np.abs(np.sin(np.arange(len(CANDIDATES))))


def _chooser(monkeypatch, candidates, mean, std, method, k, kappa=1.0):
    monkeypatch.setattr(baselines, "ResponseModel", lambda *a, **kw: FakeModel(mean, std))
    chooser = ModelChooser(method, kappa=kappa)
    return chooser(candidates, HISTORY, k, np.random.default_rng(0))


def test_zero_kappa_is_the_mean():
    mean, std = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    assert np.array_equal(upper_confidence_bound(mean, std, 0.0), mean)


def test_diverse_caps_a_cell_line_and_returns_k(monkeypatch):
    # UCB order is E0..E4 (all L0) and then seven other lines. A batch of 6 can be filled
    # without breaking the line cap, so L0 contributes at most MAX_PER_LINE.
    n = 12
    candidates = pd.DataFrame({
        "exp_id": [f"E{i}" for i in range(n)],
        "drug_a": "A",
        "drug_b": [f"B{i}" for i in range(n)],
        "cell_line": ["L0"] * 5 + [f"L{i}" for i in range(1, 8)],
    })
    mean = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1], float)
    picks, notes = _chooser(monkeypatch, candidates, mean, np.zeros(n), "bo_diverse", k=6)
    assert len(picks) == 6 and len(set(picks)) == 6
    lines = candidates.set_index("exp_id").loc[picks, "cell_line"]
    assert int((lines == "L0").sum()) <= MAX_PER_LINE
    assert picks[:2] == ["E0", "E1"]
    assert notes[0]["explanation_text"].startswith("bo_diverse: predicted 10.00")


def test_diverse_fills_past_the_cap_so_the_batch_is_still_k(monkeypatch):
    candidates = pd.DataFrame({
        "exp_id": ["E0", "E1", "E2"],
        "drug_a": "A", "drug_b": ["B0", "B1", "B2"],
        "cell_line": ["L0", "L0", "L0"],
    })
    mean = np.array([3.0, 2.0, 1.0])
    picks, notes = _chooser(monkeypatch, candidates, mean, np.zeros(3), "bo_diverse", k=3)
    assert picks == ["E0", "E1", "E2"]
    assert len(notes) == 3


def test_diverse_caps_a_drug_pair(monkeypatch):
    candidates = pd.DataFrame({
        "exp_id": ["E0", "E1", "E2", "E3"],
        "drug_a": ["A", "A", "C", "E"],
        "drug_b": ["B", "B", "D", "F"],
        "cell_line": ["L0", "L1", "L2", "L3"],
    })
    mean = np.array([4.0, 3.0, 2.0, 1.0])
    picks, _ = _chooser(monkeypatch, candidates, mean, np.zeros(4), "bo_diverse", k=2)
    assert picks == ["E0", "E2"]


def test_bo_on_a_fixed_case_is_unchanged(monkeypatch):
    monkeypatch.setattr(baselines, "ResponseModel", lambda *a, **k: FakeModel(MEAN, STD))
    picks, _ = make_baseline("bo")(CANDIDATES, HISTORY, 10, np.random.default_rng(5))
    expected = list(CANDIDATES["exp_id"].iloc[
        np.argsort(-upper_confidence_bound(MEAN, STD), kind="stable")[:10]])
    assert picks == expected
