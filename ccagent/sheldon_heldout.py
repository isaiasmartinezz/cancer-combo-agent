"""Held-out predictions for SHELDON, made the same way as the agent's (decision log, Nov 29).

The agent's held-out step (`AgentChooser.predict_heldout`) runs after the last pick: one call,
the agent's system prompt (instructions plus the reference block of visible lines), the
PREDICT_HELDOUT prompt with the held-out lines' genetics, and its hypotheses. SHELDON has no
such step, so its run is scored on discovery only unless its hypotheses go through the same
call. That happens here, after SHELDON's run is over, so nothing SHELDON did changes:

  1. Final hypotheses: SHELDON's own list at the end of the run (`sheldon.final` in its trace).
     Those it shelved (refined into a later one, superseded, or set aside) are left out and
     listed with SHELDON's reason; the rest are its standing hypotheses.
  2. Restate: one call (RESTATE_SHELDON) turns each into the agent's format, one item per drug
     pair it predicts will score high. SHELDON writes multi-pair statements, which the held-out
     step cannot score one prediction at a time. Code checks that every drug and every cell
     line an item names appears in the source statement, so the restatement cannot add claims.
  3. Status: the items are scored by the agent's own rule (HypothesisBook.rescore) on SHELDON's
     250 results, so they show the same status and score fields as the agent's hypotheses.
  4. Predict: the agent's held-out step, unchanged: same system prompt, prompt, checks, retry,
     model and thinking level.
The one difference from the agent is step 2, which the agent's hypotheses do not need.
Text the model writes is not checked for held-out names, as for the agent (decision log, Nov 27).
"""
import json
import re
from pathlib import Path

import pandas as pd

from ccagent import prompts, steps
from ccagent.hypotheses import Hypothesis, HypothesisBook, max_responders
from ccagent.masking import Masker
from ccagent.targets import DESCRIPTIONS, with_target

MAX_ITEMS_PER_SOURCE = 6


def final_hypotheses(trace: Path) -> list[dict]:
    """SHELDON's hypothesis list at the end of its run."""
    for line in Path(trace).read_text().splitlines():
        event = json.loads(line)
        if event.get("kind") == "sheldon.final":
            return event["hypotheses"]
    raise ValueError(f"{trace} has no sheldon.final event (did the run finish?)")


def standing(hypotheses: list[dict]) -> tuple[list[dict], list[dict]]:
    """(standing, shelved): SHELDON's own verdict, nothing re-judged here."""
    keep = [h for h in hypotheses if h.get("status") != "shelved"]
    left = [{"id": h["id"], "status": h["status"], "reason": h.get("reason", "")}
            for h in hypotheses if h.get("status") == "shelved"]
    return keep, left


def _named(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE) is not None


def restate(client, system: str, sources: list[dict], drug_ids: set[str], visible: set[str]):
    """Step 2. Returns (items, record); items None after two failed answers."""
    cap = max_responders(len(visible))
    by_id = {h["id"]: h["statement"] for h in sources}
    rows = [{"id": h["id"], "statement": h["statement"]} for h in sources]
    prompt = prompts.RESTATE_SHELDON.format(max_responders=cap) + \
        "\n\n## Hypotheses\n" + json.dumps(rows, indent=1)
    fields = {"source_id": str, "drugs": list, "statement": str, "predicted_responders": list,
              "responder_feature": str}

    def check(items):
        problems, per_source = [], {}
        for i, item in enumerate(items, 1):
            label = f"item {i}"
            if bad := steps._missing(item, fields, label):
                problems += bad
                continue
            src = item["source_id"]
            if src not in by_id:
                problems.append(f"{label}: source_id {src!r} is not one of {sorted(by_id)}")
                continue
            per_source[src] = per_source.get(src, 0) + 1
            text, drugs = by_id[src], item["drugs"]
            if len(set(drugs)) != 2:
                problems.append(f"{label}: give exactly two different drugs")
            for d in drugs:
                if d not in drug_ids:
                    problems.append(f"{label}: {d!r} is not a drug ID in the reference list")
                elif not _named(text, d):
                    problems.append(f"{label}: {d} does not appear in {src}'s text")
            if not item["statement"].strip():
                problems.append(f"{label}: the statement is empty")
            lines = item["predicted_responders"]
            if bad := sorted(set(lines) - visible):
                problems.append(f"{label}: not cell lines in the reference list: {bad}")
            if missing := sorted(x for x in set(lines) & visible if not _named(text, x)):
                problems.append(f"{label}: {src}'s text does not name {missing}")
            if len(set(lines)) > cap:
                problems.append(f"{label}: name at most {cap} responders")
        problems += [f"at most {MAX_ITEMS_PER_SOURCE} items per hypothesis; {s} has {n}"
                     for s, n in sorted(per_source.items()) if n > MAX_ITEMS_PER_SOURCE]
        return problems

    return steps.run_step(client, system, prompt, "restate_sheldon", "items", check)


def as_book(items: list[dict], history: pd.DataFrame, target: str) -> HypothesisBook:
    """Step 3: the restated items as agent hypotheses, scored by the agent's rule."""
    book = HypothesisBook()
    for i, item in enumerate(items, 1):
        hid = f"S{i}"
        book.items[hid] = Hypothesis(
            id=hid, statement=item["statement"], drugs=tuple(item["drugs"]),
            level="mechanistic", predicted_responders=tuple(sorted(set(
                item["predicted_responders"]))),
            responder_feature=item["responder_feature"],
            rationale=f"Restated from SHELDON hypothesis {item['source_id']}.",
            round_added=0)
    book.rescore(with_target(history, target), target, round_num=0)
    return book


def predict(client, *, trace: Path, history: pd.DataFrame, annotations: pd.DataFrame,
            line_summaries: dict[str, str], visible: set[str], heldout: set[str],
            target: str = "joint") -> dict:
    """Steps 1-4 for one SHELDON seed. The result mirrors the agent's
    _heldout_predictions.json, plus where each prediction came from."""
    if leaked := sorted(set(history["cell_line"]) & heldout):
        raise prompts.LeakError(f"SHELDON's results include held-out lines: {leaked}")
    system = prompts.SYSTEM + "\n\n" + prompts.reference_block(
        annotations, line_summaries, visible, Masker())  # the agent's system prompt
    calls: list[dict] = []

    def record(rec):
        calls.extend({"round": "final", "step": rec.step, **a} for a in rec.attempts)

    sources, shelved = standing(final_hypotheses(trace))
    out = {"standing": [h["id"] for h in sources], "shelved": shelved,
           "restated": None, "predictions": None}
    if not sources:
        out["restated"], out["predictions"] = [], []
        return {**out, "calls": calls}
    items, rec = restate(client, system, sources, set(annotations["drug_id"]), visible)
    record(rec)
    if items is None:
        return {**out, "calls": calls}
    book = as_book(items, history, target)
    hyps = list(book.items.values())
    out["restated"] = [{**h.__dict__, "source_id": it["source_id"]}
                       for h, it in zip(hyps, items, strict=True)]
    if not hyps:
        out["predictions"] = []
        return {**out, "calls": calls}
    lines = {line: line_summaries.get(line, "genetics unknown") for line in sorted(heldout)}
    prompt = prompts.heldout_prompt(hyps, lines, DESCRIPTIONS[target], Masker())
    preds, rec = steps.predict_heldout(client, system, prompt, hyps, set(lines))
    record(rec)
    if preds is not None:
        by_id, src = book.items, {h.id: it["source_id"] for h, it in zip(hyps, items,
                                                                          strict=True)}
        out["predictions"] = [
            {"hypothesis_id": p["hypothesis_id"], "source_id": src[p["hypothesis_id"]],
             "drugs": by_id[p["hypothesis_id"]].drugs,
             "statement": by_id[p["hypothesis_id"]].statement,
             "responder_feature": by_id[p["hypothesis_id"]].responder_feature,
             "status": by_id[p["hypothesis_id"]].status,
             "predicted_responders": sorted(p["predicted_responders"]),
             "reason": p["reason"]} for p in preds]
    return {**out, "calls": calls}
