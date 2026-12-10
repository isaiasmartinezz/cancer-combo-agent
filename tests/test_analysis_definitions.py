from pathlib import Path

import pandas as pd
import pytest

from ccagent.evaluation import visible_truth
from scripts.analyze_definitions import definition_counts, load_picks

pytestmark = pytest.mark.skipif(
    not Path("data/processed/oneil.csv").exists()
    or not Path("runs/analysis/summary_by_method.csv").exists(),
    reason="needs the built dataset and summary_by_method.csv",
)


def test_joint_within_line_matches_the_summary_table():
    counts = definition_counts(load_picks(), visible_truth())
    summary = pd.read_csv("runs/analysis/summary_by_method.csv")
    primary = counts[counts["definition"] == "joint_within_line"]
    for method, seed in (("SHELDON", 0), ("Bayesian optimization", 2), ("Random", 4)):
        got = primary[(primary["method"] == method) & (primary["seed"] == seed)]["strong"]
        expected = summary[(summary["method"] == method) & (summary["seed"] == seed)]["strong"]
        assert int(got.iloc[0]) == int(expected.iloc[0])
