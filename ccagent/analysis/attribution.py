"""Where the gain over Bayesian optimization comes from.

In every batch the agent and SHELDON chose k experiments from a shortlist that is in BO's order,
so BO's batch in that same state is the first k rows. Comparing the two batches gives:
  added      strong experiments the method picked that BO's batch would not have contained
  displaced  strong experiments in BO's batch that the method passed over
  net        added - displaced, which equals hits(picks) - hits(BO's batch)
This is a comparison within the method's own state, not against BO's separate run.
"""
import math
from collections.abc import Mapping

import pandas as pd

from ccagent.analysis import logs, parse

BANDS = {"rows_1_10": (1, 10), "rows_11_25": (11, 25), "rows_26_50": (26, 50)}


def batch_stats(shortlist: list[str], picks: list[str], strong: Mapping[str, bool]) -> dict:
    """Compare one batch of picks with BO's batch (the first len(picks) shortlist rows)."""
    position = {e: i + 1 for i, e in enumerate(shortlist)}
    off = [e for e in picks if e not in position]
    if off:
        raise ValueError(f"picks not on their shortlist: {off}")
    k = len(picks)
    a, b = set(picks), set(shortlist[:k])
    hits = lambda ids: int(sum(bool(strong[e]) for e in ids))  # noqa: E731
    added, displaced = hits(a - b), hits(b - a)
    if added - displaced != hits(a) - hits(b):
        raise AssertionError("net does not equal hits(picks) - hits(BO batch)")
    available = hits(shortlist)
    return {"k": k, "positions": [position[e] for e in picks], "hits": hits(a),
            "bo_hits": hits(b), "added": added, "displaced": displaced,
            "net": added - displaced, "available": available,
            "capture": hits(a) / min(k, available) if available else math.nan,
            "overlap": len(a & b) / k}


def agent_batches(method: str, seed: int, strong: Mapping[str, bool],
                  root: str = "runs/agent") -> tuple[list[dict], int]:
    """One record per agent round, and the number of rounds that fell back to BO's batch (no
    accepted select call; these are left out)."""
    arm = logs.AGENT_ARMS[method]
    log, calls = logs.agent_log(arm, seed, root), logs.agent_calls(arm, seed, root)
    records, fallbacks = [], 0
    for r in sorted(x for x in log["round"].unique() if x >= 1):
        call = logs.accepted_call(calls, int(r), "select")
        if call is None:
            fallbacks += 1
            continue
        picks = log.loc[log["round"] == r, "exp_id"].tolist()
        stats = batch_stats(parse.agent_shortlist(call["prompt"]), picks, strong)
        records.append({"method": method, "seed": seed, "round": int(r), **stats})
    return records, fallbacks


def sheldon_batches(seed: int, strong: Mapping[str, bool],
                    root: str = "runs/sheldon") -> list[dict]:
    """One record per accepted run_experiments call. The c-th accepted call is run-log round c;
    its shortlist is the latest get_shortlist result before it."""
    log = logs.sheldon_log(seed, root)
    records, shortlist, c = [], None, 0
    for r in logs.sheldon_retrievals(seed, root):
        if r["tool"] == "get_shortlist" and r["ok"]:
            shortlist = parse.sheldon_shortlist(r["summary"])
        elif r["tool"] == "run_experiments" and r["ok"]:
            c += 1
            picks = log.loc[log["round"] == c, "exp_id"].tolist()
            if sorted(picks) != sorted(r["arguments"]["exp_ids"]):
                raise ValueError(f"SHELDON seed {seed} call {c}: run log and tool call differ")
            if shortlist is None:
                raise ValueError(f"SHELDON seed {seed} call {c}: no shortlist before it")
            records.append({"method": "SHELDON", "seed": seed, "round": c,
                            **batch_stats(shortlist, picks, strong)})
    if c != log["round"].max():
        raise ValueError(f"SHELDON seed {seed}: {c} accepted calls, log has "
                         f"{log['round'].max()} rounds")
    return records


def summarize(batches: pd.DataFrame) -> pd.DataFrame:
    """Per method and seed: summed added, displaced and net; picks and their hits; mean overlap
    and capture; and the share of picks in each band of shortlist rows."""
    rows = []
    for (method, seed), g in batches.groupby(["method", "seed"], sort=False):
        positions = [p for ps in g["positions"] for p in ps]
        row = {"method": method, "seed": seed, "batches": len(g), "picks": len(positions),
               "hits": int(g["hits"].sum()), "bo_hits": int(g["bo_hits"].sum()),
               "added": int(g["added"].sum()), "displaced": int(g["displaced"].sum()),
               "net": int(g["net"].sum()), "mean_overlap": round(g["overlap"].mean(), 3),
               "mean_capture": round(g["capture"].mean(), 3)}
        for band, (lo, hi) in BANDS.items():
            row[f"share_{band}"] = round(sum(lo <= p <= hi for p in positions)
                                         / len(positions), 3)
        rows.append(row)
    return pd.DataFrame(rows)
