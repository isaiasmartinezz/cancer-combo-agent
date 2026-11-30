"""Held-out predictions for finished SHELDON seeds, made the same way as the agent's
(ccagent/sheldon_heldout.py). Runs after SHELDON's run, so SHELDON's results are unchanged.

Offline by default: a scripted fake model (a wiring check, not a result). Real calls need
--client real and --allow-llm, as for the agent, and go through the same client, spend log and
caps; --max-usd caps this step per seed (two calls, a few cents each). --budget-usd raises
the key's total cap for this script only (used once, Nov 29, at Isaias's go-ahead).

Reads runs/sheldon/sheldon_joint_seed<N>.csv and SHELDON's trace for that seed. Writes
runs/sheldon/sheldon_<client>_joint_seed<N>_heldout_predictions.json and _heldout_calls.jsonl;
a seed whose predictions file exists is skipped unless --overwrite.
Usage: python -m scripts.sheldon_heldout --seeds 0 [--client real --allow-llm] [--key 2]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from ccagent.lab import SimLab, read_heldout
from ccagent.llm import FakeLLMClient, add_llm_args, get_client
from ccagent.sheldon_heldout import predict

OUT = Path("runs/sheldon")


def find_trace(seed: int, root: Path = OUT) -> Path:
    found = sorted(root.glob(f"sheldon_runs/*__seed{seed}__*/traces/seed{seed}.jsonl"))
    if len(found) != 1:
        raise SystemExit(f"expected one SHELDON trace for seed {seed}, found {len(found)}: "
                         f"{[str(f) for f in found]}")
    return found[0]


def fake_responder(system: str, prompt: str) -> str:
    """Restates nothing beyond the first standing hypothesis's first two drugs, predicts no
    responders: enough to run every step offline."""
    if '"items"' in prompt:
        rows = json.loads(prompt.split("## Hypotheses\n", 1)[1])
        drugs = [d.split(": ")[0][2:] for d in system.split("## Drugs\n", 1)[1].splitlines()
                 if d.startswith("- ")]
        named = [d for d in drugs if d in rows[0]["statement"]][:2] if rows else []
        items = [{"source_id": rows[0]["id"], "drugs": named, "statement": "restated",
                  "predicted_responders": [], "responder_feature": ""}] if len(named) == 2 \
            else []
        return json.dumps({"items": items})
    ids = sorted(set(part.split('"', 1)[0] for part in prompt.split('"id": "')[1:]))
    return json.dumps({"predictions": [{"hypothesis_id": i, "predicted_responders": [],
                                        "reason": "offline"} for i in ids]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--target", default="joint")
    parser.add_argument("--client", choices=["fake", "real"], default="fake")
    parser.add_argument("--max-usd", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="one-off override of the key's total cap (settings.BUDGET_USD); "
                             "only with the account holder's go-ahead")
    add_llm_args(parser)
    args = parser.parse_args()
    if args.client == "real":
        from dotenv import load_dotenv

        load_dotenv()
    annotations = pd.read_csv("data/reference/drug_annotations.csv")
    summaries = pd.read_csv("data/processed/cell_line_summaries.csv")
    line_summaries = dict(zip(summaries["cell_line"], summaries["summary"], strict=True))
    heldout = set(read_heldout())
    visible = set(SimLab.from_files().candidates()["cell_line"])
    for seed in args.seeds:
        stem = OUT / f"sheldon_{args.client}_{args.target}_seed{seed}"
        target_file = Path(f"{stem}_heldout_predictions.json")
        if target_file.exists() and not args.overwrite:
            print(f"seed {seed} skipped: {target_file} exists; --overwrite reruns it")
            continue
        history = pd.read_csv(OUT / f"sheldon_{args.target}_seed{seed}.csv")
        client = FakeLLMClient(responder=fake_responder) if args.client == "fake" else \
            get_client("real", allow_llm=args.allow_llm, run_id=f"sheldon_heldout_seed{seed}",
                       key=args.key, max_run_usd=args.max_usd, budget_usd=args.budget_usd)
        result = predict(client, trace=find_trace(seed), history=history,
                         annotations=annotations, line_summaries=line_summaries,
                         visible=visible, heldout=heldout, target=args.target)
        calls = result.pop("calls")
        with open(f"{stem}_heldout_calls.jsonl", "w") as f:
            for call in calls:
                f.write(json.dumps(call) + "\n")
        target_file.write_text(json.dumps(result, indent=1, default=list))  # last
        n = "failed" if result["predictions"] is None else len(result["predictions"])
        cost = sum(c.get("cost_usd") or 0 for c in calls)
        print(f"seed {seed}: {len(result['standing'])} standing SHELDON hypotheses, "
              f"{0 if result['restated'] is None else len(result['restated'])} restated, "
              f"predictions {n}; {len(calls)} calls, ${cost:.2f}")


if __name__ == "__main__":
    main()
