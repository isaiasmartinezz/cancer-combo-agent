import math

import pandas as pd
import pytest

from ccagent.analysis.attribution import batch_stats, summarize

SHORTLIST = ["E1", "E2", "E3", "E4", "E5", "E6"]
STRONG = {"E1": True, "E2": False, "E3": False, "E4": True, "E5": True, "E6": False}


def test_added_displaced_and_net_on_a_known_case():
    # BO's batch is E1, E2, E3 (one strong). The picks keep E2 and swap in E4 and E5.
    s = batch_stats(SHORTLIST, ["E2", "E4", "E5"], STRONG)
    assert (s["added"], s["displaced"], s["net"]) == (2, 1, 1)
    assert (s["hits"], s["bo_hits"]) == (2, 1)
    assert s["net"] == s["hits"] - s["bo_hits"]
    assert s["positions"] == [2, 4, 5]
    assert s["overlap"] == pytest.approx(1 / 3)
    assert s["capture"] == pytest.approx(2 / 3)  # 3 strong available, 3 picks


def test_bo_batch_itself_adds_and_displaces_nothing():
    s = batch_stats(SHORTLIST, ["E1", "E2", "E3"], STRONG)
    assert (s["added"], s["displaced"], s["net"], s["overlap"]) == (0, 0, 0, 1.0)


def test_capture_is_nan_when_nothing_strong_is_available():
    s = batch_stats(["E2", "E3", "E6"], ["E2"], STRONG)
    assert math.isnan(s["capture"])


def test_pick_off_the_shortlist_raises():
    with pytest.raises(ValueError, match="not on their shortlist"):
        batch_stats(SHORTLIST, ["E1", "E9"], STRONG)


def test_summarize_sums_batches_and_bands():
    rows = [{"method": "M", "seed": 0, "round": r, **batch_stats(SHORTLIST, p, STRONG)}
            for r, p in [(1, ["E2", "E4", "E5"]), (2, ["E1", "E2", "E3"])]]
    out = summarize(pd.DataFrame(rows)).iloc[0]
    assert (out["added"], out["displaced"], out["net"], out["picks"]) == (2, 1, 1, 6)
    assert out["share_rows_1_10"] == 1.0
