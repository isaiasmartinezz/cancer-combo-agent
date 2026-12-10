import numpy as np
import pandas as pd

from ccagent.strong import PRIMARY, strong_labels
from scripts.analyze_noise import resampled_counts


def test_zero_sd_collapses_the_band_to_the_point_estimate():
    rng = np.random.default_rng(0)
    n = 40
    truth = pd.DataFrame({
        "cell_line": [f"L{i % 4}" for i in range(n)],
        "synergy": rng.normal(size=n),
        "inhibition": rng.normal(size=n),
    }, index=[f"E{i}" for i in range(n)])
    picks = truth.index[:8].to_numpy()
    labels, _ = strong_labels(truth, PRIMARY)
    point = int(labels.loc[picks].sum())
    counts = resampled_counts(truth, np.zeros(n), np.zeros(n), picks, draws=20, seed=2026)
    assert counts.mean() == point
    assert np.all(counts == point)
