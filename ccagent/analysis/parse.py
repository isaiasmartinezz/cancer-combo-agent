"""Parsers for the text the methods were shown: the shortlist inside an agent prompt and inside a
SHELDON get_shortlist result. Both are the CSV written by prompts.fmt_shortlist, best first."""
import csv
import io
import json
import re

AGENT_SHORTLIST = "## Shortlist\n"
SHELDON_SHORTLIST = "Shortlist, best first:\n"


def shortlist_ids(csv_text: str) -> list[str]:
    """The exp_ids of a shortlist CSV in row order. Reads up to the first blank line."""
    block = csv_text.split("\n\n", 1)[0].strip()
    rows = list(csv.DictReader(io.StringIO(block)))
    if not rows or "exp_id" not in rows[0]:
        raise ValueError(f"not a shortlist CSV: {csv_text[:80]!r}")
    return [r["exp_id"] for r in rows]


def agent_shortlist(prompt: str) -> list[str]:
    """Shortlist order shown in an agent prompt. Row i is shortlist position i."""
    if AGENT_SHORTLIST not in prompt:
        raise ValueError("prompt has no '## Shortlist' section")
    return shortlist_ids(prompt.split(AGENT_SHORTLIST, 1)[1])


def sheldon_shortlist(summary: str) -> list[str]:
    """Shortlist order returned by SHELDON's get_shortlist tool."""
    if SHELDON_SHORTLIST not in summary:
        raise ValueError(f"not a get_shortlist result: {summary[:80]!r}")
    return shortlist_ids(summary.split(SHELDON_SHORTLIST, 1)[1])


# ---------- literature and hypotheses ----------

AGENT_LITERATURE = "## Literature\n"
AGENT_HYPOTHESES = "## Hypotheses\n"
NO_LITERATURE = "(no literature retrieved)"
SHELDON_NO_LITERATURE = "no cached literature for this query"
_PAPER = re.compile(r"^\[PMID:(\d+)\] \((\d+)\) ")
_CLASSES = ": their drug classes together (not these exact compounds)"


def heading_kind(heading: str) -> tuple[str, tuple[str, ...]]:
    """('mechanism', (A,)), ('together', (A, B)) or ('classes', (A, B)) for a literature
    heading written by the agent or by SHELDON's literature tools."""
    for suffix, kind in ((": mechanism", "mechanism"), (": together", "together"),
                         (_CLASSES, "classes")):
        if heading.endswith(suffix):
            drugs = tuple(heading[: -len(suffix)].split(" + "))
            if len(drugs) == (1 if kind == "mechanism" else 2):
                return kind, drugs
    raise ValueError(f"unknown literature heading: {heading!r}")


def literature_sections(text: str) -> list[dict]:
    """Sections of a literature block: [{'heading', 'kind', 'drugs', 'pmids'}]. Text before the
    first heading (the reading note) is ignored. A heading always has at least one paper."""
    sections: list[dict] = []
    for block in text.split("\n\n"):
        if block.startswith("### "):
            heading = block[4:].split("\n", 1)[0].strip()
            kind, drugs = heading_kind(heading)
            sections.append({"heading": heading, "kind": kind, "drugs": drugs, "pmids": []})
        elif sections and (m := _PAPER.match(block)):
            sections[-1]["pmids"].append(m.group(1))
    empty = [s["heading"] for s in sections if not s["pmids"]]
    if empty:
        raise ValueError(f"literature headings without papers: {empty}")
    return sections


def agent_literature(prompt: str) -> list[dict]:
    """Literature shown in a hypothesize prompt (its last section); [] when none was retrieved."""
    if AGENT_LITERATURE not in prompt:
        raise ValueError("prompt has no '## Literature' section")
    body = prompt.split(AGENT_LITERATURE, 1)[1]
    return [] if body.strip().endswith(NO_LITERATURE) else literature_sections(body)


def sheldon_literature(summary: str) -> list[dict]:
    """Literature returned by SHELDON's drug_literature or pair_literature; [] when empty."""
    return [] if summary.strip() == SHELDON_NO_LITERATURE else literature_sections(summary)


def select_hypotheses(prompt: str) -> list[dict]:
    """The hypotheses offered in a select prompt (a JSON list, or none yet)."""
    if AGENT_HYPOTHESES not in prompt:
        raise ValueError("prompt has no '## Hypotheses' section")
    body = prompt.split(AGENT_HYPOTHESES, 1)[1].split("\n\n## ", 1)[0].strip()
    return json.loads(body) if body.startswith("[") else []
