import numpy as np
import pandas as pd
import pytest

from ccagent.heldout_eval import (
    covers,
    null_gaps,
    null_gaps_shared,
    score,
    summarize,
    summarize_shared,
)

LINES = [f"L{i}" for i in range(10)]


def truth(values: dict[tuple[str, str], list[float]]) -> pd.DataFrame:
    """values: (drug_a, drug_b) -> one value per line in LINES; strong = value >= 0.9."""
    rows = [{"drug_a": a, "drug_b": b, "cell_line": line, "value": v, "strong": float(v >= 0.9)}
            for (a, b), vs in values.items() for line, v in zip(LINES, vs, strict=True)]
    return pd.DataFrame(rows)


T = truth({("A", "B"): [1.0, 0.9, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
           ("A", "C"): [0.5] * 10, ("C", "D"): [0.0, 0.0] + [1.0] * 8})


def test_gap_is_named_lines_minus_the_rest_within_the_pair():
    s = score(["A", "B"], ["L0", "L1"], T)
    assert s.n_pairs == 1 and s.n_named == 2
    assert s.gap == pytest.approx(0.95 - 0.2)
    assert s.strong_named == 1.0 and s.strong_other == 0.0


def test_one_drug_hypothesis_covers_every_pair_with_that_drug():
    assert covers(["A"], "A", "C") and covers(["A"], "B", "A") and not covers(["A"], "C", "D")
    s = score(["A"], ["L0"], T)
    assert s.n_pairs == 2 and s.gap == pytest.approx((1.0 + 0.5) / 2 - (np.mean(
        [0.9] + [0.2] * 8) + 0.5) / 2)


def test_wrong_direction_is_negative_and_no_lines_is_not_tested():
    assert score(["C", "D"], ["L0", "L1"], T).gap == pytest.approx(-1.0)
    assert score(["A", "B"], [], T) is None
    assert score(["X", "Y"], ["L0"], T) is None  # covers no pair
    with pytest.raises(ValueError):
        score(["A", "B"], ["NOT_HELD_OUT"], T)


def test_null_is_centred_on_zero_and_a_perfect_prediction_beats_it():
    s = score(["A", "B"], ["L0", "L1"], T)
    null = null_gaps([s], draws=5000)
    assert abs(null.mean()) < 0.02 and (null >= s.gap).mean() < 0.05  # 1 of 45 subsets ties


def test_summary_counts_no_fit_and_dedupes_repeats():
    preds = [{"drugs": ["A", "B"], "predicted_responders": ["L0", "L1"]},
             {"drugs": ["B", "A"], "predicted_responders": ["L1", "L0"]},  # same claim
             {"drugs": ["C", "D"], "predicted_responders": []}]
    full, once = summarize(preds, T), summarize(preds, T, dedupe=True)
    assert (full["predictions"], full["no_fit"], full["tested"]) == (3, 1, 2)
    assert once["tested"] == 1 and once["mean_gap"] == full["mean_gap"]
    assert full["share_positive"] == 1.0 and full["p_value"] < 0.05


def test_empty_summary_has_no_scores():
    out = summarize([{"drugs": ["A", "B"], "predicted_responders": []}], T)
    assert out["tested"] == 0 and out["mean_gap"] is None and out["p_value"] is None


def test_shared_null_is_one_when_every_line_has_the_same_value():
    equal = truth({("A", "B"): [0.5] * 10})
    s = score(["A", "B"], ["L0"], equal)
    assert s.gap == pytest.approx(0.0)
    null = null_gaps_shared([s], draws=200)
    assert np.allclose(null, 0.0)
    out = summarize_shared([{"drugs": ["A", "B"], "predicted_responders": ["L0"]}], equal)
    assert out["p_value"] == 1.0


def test_shared_null_gives_a_perfect_prediction_a_small_p():
    s = score(["A", "B"], ["L0", "L1"], T)
    null = null_gaps_shared([s], draws=5000)
    assert (null >= s.gap).mean() < 0.05
    out = summarize_shared([{"drugs": ["A", "B"], "predicted_responders": ["L0", "L1"]}], T)
    assert out["p_value"] < 0.05
