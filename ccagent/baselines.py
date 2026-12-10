"""Selection methods that use no language model: the ladder the agent has to beat.

  random            pick at random from every untested experiment
  uncertainty       pick the ones the response model is least sure about
  bo                Bayesian optimization: highest predicted value plus kappa * uncertainty.
                    kappa 0 is greedy: the score is the predicted mean alone.
  bo_diverse        the same score as bo, but a batch may hold at most MAX_PER_LINE
                    experiments in one cell line and MAX_PER_PAIR in one drug pair. BO's
                    top-k batches cluster in a few cell lines (seen in
                    runs/analysis/famous_obscure.csv and the attribution overlap). The caps
                    bound within-batch redundancy, the property that distinguishes
                    information-aware acquisition from naive top-k. If the caps leave the
                    batch short, the next-best scores fill it.
  shortlist_random  pick at random from the agent's own 50-candidate shortlist. This is the
                    fair bar for the agent: it answers "does the language model choose better
                    than chance within the list it is handed?"
"""
import numpy as np
import pandas as pd

from ccagent.model import ResponseModel
from ccagent.shortlist import KAPPA, make_shortlist, upper_confidence_bound
from ccagent.targets import with_target

MAX_PER_LINE = 2
MAX_PER_PAIR = 1
METHODS = ("random", "uncertainty", "bo", "bo_diverse", "shortlist_random")
MODEL_METHODS = ("uncertainty", "bo", "bo_diverse", "shortlist_random")


def random_chooser(candidates: pd.DataFrame, history: pd.DataFrame, k: int,
                   rng: np.random.Generator):
    picks = list(rng.choice(candidates["exp_id"].to_numpy(), size=k, replace=False))
    return picks, [{"explanation_level": "none", "explanation_text": "random pick"}] * k


def diverse_indices(candidates: pd.DataFrame, ucb: np.ndarray, k: int) -> np.ndarray:
    """Indices of a k-batch: descending UCB, capped, then filled if the caps fall short.

    Deterministic walk over a stable UCB sort. No random draw.
    """
    order = np.argsort(-np.asarray(ucb, float), kind="stable")
    chosen: list[int] = []
    skipped: list[int] = []
    per_line: dict[str, int] = {}
    per_pair: dict[tuple, int] = {}
    lines = candidates["cell_line"].to_numpy()
    pairs = list(zip(candidates["drug_a"].to_numpy(), candidates["drug_b"].to_numpy(),
                     strict=True))
    for raw in order:
        if len(chosen) >= k:
            break
        i = int(raw)
        line, pair = str(lines[i]), (str(pairs[i][0]), str(pairs[i][1]))
        if per_line.get(line, 0) >= MAX_PER_LINE or per_pair.get(pair, 0) >= MAX_PER_PAIR:
            skipped.append(i)
            continue
        chosen.append(i)
        per_line[line] = per_line.get(line, 0) + 1
        per_pair[pair] = per_pair.get(pair, 0) + 1
    if len(chosen) < k:
        chosen.extend(skipped[:k - len(chosen)])
    return np.asarray(chosen, dtype=int)


class ModelChooser:
    """Shared by the methods that use the response model."""

    def __init__(self, method: str, target: str = "joint", tissue: dict | None = None,
                 kappa: float = KAPPA, seed: int = 0, with_genetics: bool = True):
        if method not in MODEL_METHODS:
            raise ValueError(f"method must be one of {MODEL_METHODS}")
        self.method, self.target, self.tissue = method, target, tissue
        self.kappa, self.seed, self.with_genetics = kappa, seed, with_genetics
        self.model: ResponseModel | None = None

    def __call__(self, candidates: pd.DataFrame, history: pd.DataFrame, k: int,
                 rng: np.random.Generator):
        if self.model is None:  # the first call's candidates hold every visible cell line
            self.model = ResponseModel(candidates["cell_line"].unique(), tissue=self.tissue,
                                       with_genetics=self.with_genetics, seed=self.seed)
        past = with_target(history, self.target)
        if self.method == "shortlist_random":
            shortlist = make_shortlist(candidates, past, rng, model=self.model,
                                       target=self.target, kappa=self.kappa)
            chosen = rng.choice(len(shortlist), size=k, replace=False)
            note = {"explanation_level": "none",
                    "explanation_text": "random pick from the 50-candidate shortlist"}
            return list(shortlist["exp_id"].iloc[chosen]), [note] * k

        mean, std = self.model.fit(past, self.target).predict(candidates)
        if self.method == "bo_diverse":
            best = diverse_indices(candidates, upper_confidence_bound(mean, std, self.kappa), k)
            notes = [{"explanation_level": "none",
                      "explanation_text": f"bo_diverse: predicted {mean[i]:.2f}, "
                                          f"uncertainty {std[i]:.2f}"} for i in best]
            return list(candidates["exp_id"].iloc[best]), notes

        score = std if self.method == "uncertainty" \
            else upper_confidence_bound(mean, std, self.kappa)
        best = np.argsort(-score, kind="stable")[:k]
        notes = [{"explanation_level": "none",
                  "explanation_text": f"{self.method}: predicted {mean[i]:.2f}, "
                                      f"uncertainty {std[i]:.2f}"} for i in best]
        return list(candidates["exp_id"].iloc[best]), notes


def make_baseline(method: str, **kwargs):
    if method == "random":
        return random_chooser
    return ModelChooser(method, **kwargs)
