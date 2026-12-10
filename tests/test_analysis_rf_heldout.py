import numpy as np
import pandas as pd
import pytest

from ccagent.analysis import rf_heldout
from ccagent.heldout_eval import score

LINES = ["L0", "L1", "L2", "L3"]
VALUES = {"L0": 0.95, "L1": 0.10, "L2": 0.80, "L3": 0.20}
TRUTH = pd.DataFrame([
    {"exp_id": f"E{i}", "drug_a": "A", "drug_b": "B", "cell_line": line,
     "value": VALUES[line], "strong": float(VALUES[line] >= 0.9)}
    for i, line in enumerate(LINES)
]).set_index("exp_id")
LOG = pd.DataFrame({"cell_line": ["L0", "L1"], "drug_a": ["A", "A"], "drug_b": ["B", "B"],
                    "synergy": [1.0, 2.0], "inhibition": [3.0, 4.0]})
# Highest values are L0 and L2. The stub's highest scores are L1 and L3.
STUB_SCORE = {"L0": 0.0, "L1": 10.0, "L2": 0.0, "L3": 9.0}


class Stub:
    def __init__(self, cell_lines, tissue=None, with_genetics=True, seed=0):
        self.cell_lines = list(cell_lines)

    def fit(self, history, outcome):
        return self

    def predict(self, candidates):
        mean = candidates["cell_line"].map(STUB_SCORE).to_numpy(dtype=float)
        return mean, np.zeros(len(mean))


def test_best_named_lines_match_the_max_gap_and_the_forest_names_its_top_scores(monkeypatch):
    monkeypatch.setattr(rf_heldout, "ResponseModel", Stub)
    gaps = rf_heldout.prediction_gaps(LOG, ["A", "B"], ["L0", "L2"], TRUTH, seed=0,
                                      lines=LINES, tissue={line: "lung" for line in LINES})
    best = score(["A", "B"], ["L0", "L2"], TRUTH).gap
    forest = score(["A", "B"], ["L1", "L3"], TRUTH).gap
    assert gaps[0] == pytest.approx(best)
    assert gaps[1] == pytest.approx(forest)
    assert best > 0 > forest
