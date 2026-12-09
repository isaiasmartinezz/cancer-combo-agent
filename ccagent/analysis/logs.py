"""Loaders for saved run outputs. They fail loudly when a file is missing or malformed."""
import glob
import json
import re
from pathlib import Path

import pandas as pd

BUDGET = 250
AGENT_ARMS = {"Agent + literature": "none", "Agent, no literature": "no_literature"}


def run_log(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing run log: {path}")
    log = pd.read_csv(path)
    if len(log) != BUDGET:
        raise ValueError(f"{path} has {len(log)} rows, expected {BUDGET}")
    return log


def agent_log(arm: str, seed: int, root: str = "runs/agent") -> pd.DataFrame:
    return run_log(f"{root}/agent_real_{arm}_joint_seed{seed}.csv")


def agent_calls(arm: str, seed: int, root: str = "runs/agent") -> list[dict]:
    path = Path(f"{root}/agent_real_{arm}_joint_seed{seed}_calls.jsonl")
    if not path.exists():
        raise FileNotFoundError(f"missing call log: {path}")
    return [json.loads(line) for line in path.open()]


def accepted_call(calls: list[dict], round_: int, step: str) -> dict | None:
    """The attempt of (round, step) that passed validation, or None if none did."""
    ok = [c for c in calls if c["round"] == round_ and c["step"] == step and not c["problems"]]
    return ok[-1] if ok else None


def sheldon_log(seed: int, root: str = "runs/sheldon") -> pd.DataFrame:
    return run_log(f"{root}/sheldon_joint_seed{seed}.csv")


def sheldon_retrievals(seed: int, root: str = "runs/sheldon") -> list[dict]:
    """Every SHELDON tool call of a seed, in call order (the integer in r<N>)."""
    files = glob.glob(f"{root}/sheldon_runs/*__seed{seed}__*/retrievals/seed{seed}/r*.json")
    if not files:
        raise FileNotFoundError(f"no SHELDON retrievals for seed {seed} under {root}")
    order = {int(re.search(r"r(\d+)\.json$", f).group(1)): f for f in files}
    return [json.load(open(order[i])) for i in sorted(order)]


def agent_hypotheses(arm: str, seed: int, root: str = "runs/agent") -> list[dict]:
    path = Path(f"{root}/agent_real_{arm}_joint_seed{seed}_hypotheses.json")
    if not path.exists():
        raise FileNotFoundError(f"missing hypotheses: {path}")
    return json.load(path.open())["hypotheses"]


def sheldon_belief(seed: int, root: str = "runs/sheldon") -> dict:
    """SHELDON's final belief state for a seed (hypotheses, observations and their verdicts)."""
    files = glob.glob(f"{root}/sheldon_runs/*__seed{seed}__*/predictions.jsonl")
    if len(files) != 1:
        raise FileNotFoundError(f"expected one predictions.jsonl for seed {seed}, got {files}")
    rows = [json.loads(line) for line in open(files[0])]
    rows = [r for r in rows if r["task_id"] == f"seed{seed}"]
    if len(rows) != 1:
        raise ValueError(f"{files[0]}: expected one prediction for seed{seed}")
    return rows[0]["belief"]
