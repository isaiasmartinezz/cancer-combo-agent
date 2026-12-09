"""How the literature was used: what was shown or looked up, how much of it reached hypotheses
and picks, and whether paper-backed picks were strong more often than the rest.

Agent with literature: a pick is paper-backed when the hypothesis it cites lists papers (the run
log's source_ids). SHELDON: a pick is literature-informed when, before that batch, its pair was
looked up with pair_literature and papers came back, or both of its drugs had drug_literature
papers. Neither label shows that the papers caused the pick.
"""
from collections.abc import Mapping

import pandas as pd

from ccagent.analysis import attribution, logs, parse

LITERATURE_TOOLS = ("drug_literature", "pair_literature")
BANDS = {"rows 1-10": (1, 10), "rows 11-25": (11, 25), "rows 26-50": (26, 50)}


def band(position: int) -> str:
    for name, (lo, hi) in BANDS.items():
        if lo <= position <= hi:
            return name
    raise ValueError(f"shortlist position out of range: {position}")


def _pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 3) if n else None


def pick_table(log: pd.DataFrame, records: list[dict], backed: list[bool],
               strong: Mapping[str, bool]) -> pd.DataFrame:
    """One row per pick after the first batch: its shortlist position, whether it is
    literature-backed, and whether it was strong. `backed` is in run-log order."""
    picks = log[log["round"] >= 1].reset_index(drop=True)
    positions = [p for r in sorted(records, key=lambda r: r["round"]) for p in r["positions"]]
    if not len(picks) == len(positions) == len(backed):
        raise ValueError("picks, positions and literature labels differ in length")
    return pd.DataFrame({"exp_id": picks["exp_id"], "round": picks["round"],
                         "position": positions, "band": [band(p) for p in positions],
                         "literature": backed,
                         "strong": [bool(strong[e]) for e in picks["exp_id"]]})


def agent_funnel(seed: int, strong: Mapping[str, bool], arm: str = "none",
                 root: str = "runs/agent") -> tuple[dict, pd.DataFrame]:
    method = "Agent + literature"
    log, calls = logs.agent_log(arm, seed, root), logs.agent_calls(arm, seed, root)
    hypotheses = logs.agent_hypotheses(arm, seed, root)
    pmids, pairs, drugs, rounds_with_option = set(), set(), set(), 0
    rounds = sorted(int(r) for r in log["round"].unique() if r >= 1)
    for r in rounds:
        shown = [c for c in calls if c["round"] == r and c["step"] == "hypothesize"]
        if not shown:
            raise ValueError(f"agent seed {seed} round {r}: no hypothesize call")
        for s in parse.agent_literature(shown[0]["prompt"]):  # same across attempts
            pmids.update(s["pmids"])
            (drugs if s["kind"] == "mechanism" else pairs).add(
                s["drugs"][0] if s["kind"] == "mechanism" else _pair(*s["drugs"]))
        select = logs.accepted_call(calls, r, "select")
        if select and any(h.get("evidence_ids") for h in parse.select_hypotheses(
                select["prompt"])):
            rounds_with_option += 1
    records, _ = attribution.agent_batches(method, seed, strong, root)
    backed = log.loc[log["round"] >= 1, "source_ids"].fillna("").astype(str).str.strip().ne("")
    picks = pick_table(log, records, backed.tolist(), strong)
    lit, other = picks[picks["literature"]], picks[~picks["literature"]]
    row = {"method": method, "seed": seed, "papers_shown": len(pmids),
           "pairs_with_papers": len(pairs), "drugs_with_mechanism_papers": len(drugs),
           "hypotheses": len(hypotheses),
           "paper_backed_hypotheses": sum(bool(h.get("evidence_ids")) for h in hypotheses),
           "rounds": len(rounds), "rounds_with_paper_backed_option": rounds_with_option,
           "picks": len(picks), "literature_picks": len(lit),
           "strong_among_literature": int(lit["strong"].sum()),
           "strong_among_other": int(other["strong"].sum()),
           "rate_literature": _rate(int(lit["strong"].sum()), len(lit)),
           "rate_other": _rate(int(other["strong"].sum()), len(other))}
    return row, picks.assign(method=method, seed=seed)


def classify_empty(tool: str, arguments: dict, valid_drugs: set[str]) -> str:
    """Why a literature lookup came back empty: 'unknown_name' (an argument is not a drug ID of
    the screen), 'reversed_pair' (both valid but not in alphabetical order, so the cache key did
    not match) or 'genuinely_none'."""
    names = [arguments.get("drug")] if tool == "drug_literature" \
        else [arguments.get("drug_a"), arguments.get("drug_b")]
    if any(n not in valid_drugs for n in names):
        return "unknown_name"
    if tool == "pair_literature" and names[0] > names[1]:
        return "reversed_pair"
    return "genuinely_none"


def _relation(observation: dict) -> str:
    relations = " ".join(str(v.get("relation", "")).lower()
                         for v in (observation.get("verdicts") or {}).values())
    if "support" in relations:
        return "supports"
    return "refutes" if ("refut" in relations or "contradict" in relations) else "other"


def sheldon_funnel(seed: int, strong: Mapping[str, bool], valid_drugs: set[str],
                   root: str = "runs/sheldon") -> tuple[dict, pd.DataFrame, list[dict]]:
    log = logs.sheldon_log(seed, root)
    pmids, pairs_seen, drugs_seen, empties, lit_ids = set(), set(), set(), [], set()
    calls = with_papers = c = 0
    backed: list[bool] = []
    for r in logs.sheldon_retrievals(seed, root):
        if r["tool"] in LITERATURE_TOOLS:
            calls += 1
            lit_ids.add(str(r["id"]))
            sections = parse.sheldon_literature(r["summary"]) if r["ok"] else []
            if not sections:
                empties.append({"seed": seed, "id": r["id"], "tool": r["tool"],
                                "arguments": dict(r["arguments"]),
                                "class": classify_empty(r["tool"], r["arguments"],
                                                        valid_drugs)})
                continue
            with_papers += 1
            pmids.update(p for s in sections for p in s["pmids"])
            a = r["arguments"]
            if r["tool"] == "pair_literature":
                pairs_seen.add(_pair(a["drug_a"], a["drug_b"]))
            else:
                drugs_seen.add(a["drug"])
        elif r["tool"] == "run_experiments" and r["ok"]:
            c += 1
            rows = log[log["round"] == c]
            backed += [_pair(a, b) in pairs_seen or (a in drugs_seen and b in drugs_seen)
                       for a, b in zip(rows["drug_a"], rows["drug_b"], strict=True)]
    records = attribution.sheldon_batches(seed, strong, root)
    picks = pick_table(log, records, backed, strong)
    lit, other = picks[picks["literature"]], picks[~picks["literature"]]
    observations = logs.sheldon_belief(seed, root)["observations"]
    citing = [o for o in observations
              if any(str(s).startswith("PMID:") or str(s) in lit_ids
                     for s in (o.get("sources") or []))]
    relations = [_relation(o) for o in citing]
    classes = [e["class"] for e in empties]
    row = {"method": "SHELDON", "seed": seed, "papers_shown": len(pmids),
           "pairs_with_papers": len(pairs_seen), "drugs_with_mechanism_papers": len(drugs_seen),
           "literature_calls": calls, "calls_with_papers": with_papers,
           "empty_calls": len(empties), "empty_reversed_pair": classes.count("reversed_pair"),
           "empty_unknown_name": classes.count("unknown_name"),
           "empty_genuinely_none": classes.count("genuinely_none"),
           "observations": len(observations), "observations_citing_literature": len(citing),
           "citing_supports": relations.count("supports"),
           "citing_refutes": relations.count("refutes"),
           "citing_other": relations.count("other"),
           "picks": len(picks), "literature_picks": len(lit),
           "strong_among_literature": int(lit["strong"].sum()),
           "strong_among_other": int(other["strong"].sum()),
           "rate_literature": _rate(int(lit["strong"].sum()), len(lit)),
           "rate_other": _rate(int(other["strong"].sum()), len(other))}
    return row, picks.assign(method="SHELDON", seed=seed), empties


def position_matched(picks: pd.DataFrame) -> pd.DataFrame:
    """Strong rate of literature and other picks within each band of shortlist rows, per method,
    plus an 'all bands' row whose difference is weighted by the literature group's n per band
    (bands where either group is empty are left out of that difference)."""
    rows = []
    for method, g in picks.groupby("method", sort=False):
        weighted = weight = 0.0
        for name in BANDS:
            b = g[g["band"] == name]
            lit, other = b[b["literature"]], b[~b["literature"]]
            row = {"method": method, "band": name, "n_literature": len(lit),
                   "rate_literature": _rate(int(lit["strong"].sum()), len(lit)),
                   "n_other": len(other),
                   "rate_other": _rate(int(other["strong"].sum()), len(other))}
            if len(lit) and len(other):
                row["difference"] = round(lit["strong"].mean() - other["strong"].mean(), 3)
                weighted += len(lit) * (lit["strong"].mean() - other["strong"].mean())
                weight += len(lit)
            rows.append(row)
        lit, other = g[g["literature"]], g[~g["literature"]]
        rows.append({"method": method, "band": "all bands, position-matched",
                     "n_literature": len(lit),
                     "rate_literature": _rate(int(lit["strong"].sum()), len(lit)),
                     "n_other": len(other),
                     "rate_other": _rate(int(other["strong"].sum()), len(other)),
                     "difference": round(weighted / weight, 3) if weight else None})
    return pd.DataFrame(rows)
