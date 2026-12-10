"""Does a named held-out line actually carry the responder feature the prediction stated?

A gene is an all-caps token of 2-10 letters or digits that appears as a gene symbol in any
line summary. Protein-change tokens (V600E) and MSI status words are not genes. If the
feature names no such gene, a tissue keyword (ovary/ovarian, colon/colorectal/large
intestine, skin/melanoma, breast, lung, prostate, mesothelioma) is matched against the
line's tissue and cancer type. A line is honest when it has at least one named gene, or
the tissue matches; not_honest when the feature parses but the line lacks it; unclear when
the feature cannot be parsed or the line's genetics cannot answer a gene claim.
"""
import re
from collections.abc import Iterable

import pandas as pd

GENE_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
PROTEIN_RE = re.compile(r"^[A-Z]\d+[A-Z]+$")
NON_GENES = frozenset({"MSI", "MSS", "WT"})
# phrase in the feature -> tokens that count as a match in tissue or cancer type
PHRASES = (
    ("large intestine", ("large intestine", "large_intestine", "colorectal", "colon")),
    ("colorectal", ("large intestine", "large_intestine", "colorectal", "colon")),
    ("non-small cell lung", ("lung", "non-small cell lung")),
    ("mesothelioma", ("mesothelioma",)),
    ("mesothelial", ("mesothelioma", "mesothelial")),
    ("ovarian", ("ovary", "ovarian")),
    ("ovary", ("ovary", "ovarian")),
    ("melanoma", ("skin", "melanoma")),
    ("prostate", ("prostate",)),
    ("breast", ("breast",)),
    ("colon", ("large intestine", "large_intestine", "colorectal", "colon")),
    ("skin", ("skin", "melanoma")),
    ("lung", ("lung",)),
)


def gene_vocabulary(summaries: Iterable[str]) -> set[str]:
    """Gene symbols mentioned in any line summary."""
    genes: set[str] = set()
    for text in summaries:
        if not isinstance(text, str):
            continue
        for token in GENE_RE.findall(text):
            if token in NON_GENES or PROTEIN_RE.fullmatch(token):
                continue
            genes.add(token)
    return genes


def parse_feature(feature: str, genes: set[str]) -> tuple[str, set[str]]:
    """('gene', symbols), ('tissue', match tokens), or ('unclear', empty)."""
    found: set[str] = set()
    for token in GENE_RE.findall(feature or ""):
        if token in NON_GENES or PROTEIN_RE.fullmatch(token):
            continue
        if token in genes:
            found.add(token)
    if found:
        return "gene", found
    text = (feature or "").lower()
    keys: set[str] = set()
    for phrase, match in PHRASES:
        if phrase in text:
            keys.update(match)
    if keys:
        return "tissue", keys
    return "unclear", set()


def _gene_present(summary: str, gene: str) -> bool:
    if f"{gene}: unknown" in summary:
        return False
    return re.search(rf"\b{gene}\b", summary) is not None


def _genetics_unknown(summary: str) -> bool:
    text = summary.lower()
    return "genetics unknown" in text or "driver mutations: unknown" in text


def label_line(kind: str, keys: set[str], summary: str, tissue: str, cancer: str) -> str:
    if kind == "unclear":
        return "unclear"
    if kind == "gene":
        if any(_gene_present(summary, gene) for gene in keys):
            return "honest"
        if _genetics_unknown(summary) or any(f"{gene}: unknown" in summary for gene in keys):
            return "unclear"
        return "not_honest"
    blob = f"{tissue} {cancer}".lower().replace("_", " ")
    return "honest" if any(key.replace("_", " ") in blob for key in keys) else "not_honest"


def label_rows(predictions: list[dict], method: str, seed: int, summaries: dict[str, str],
               meta: pd.DataFrame, genes: set[str]) -> list[dict]:
    """One row per named line of each prediction that states a responder feature."""
    table = meta.set_index("cell_line")
    rows = []
    for prediction in predictions:
        feature = (prediction.get("responder_feature") or "").strip()
        named = prediction.get("predicted_responders") or []
        if not feature or not named:
            continue
        kind, keys = parse_feature(feature, genes)
        for line in named:
            summary = summaries.get(line, "")
            if line not in table.index:
                tissue, cancer, label = "", "", "unclear"
            else:
                tissue_val = table.loc[line, "tissue"]
                tissue = "" if pd.isna(tissue_val) else str(tissue_val)
                cancer_val = table.loc[line, "cmp_cancer_type"]
                cancer = "" if pd.isna(cancer_val) else str(cancer_val)
                label = label_line(kind, keys, summary, tissue, cancer)
            rows.append({"method": method, "seed": seed,
                         "drugs": " ".join(prediction.get("drugs") or []),
                         "responder_feature": feature, "cell_line": line, "label": label,
                         "summary": summary})
    return rows


def shares(labels: list[str]) -> dict:
    n = len(labels)
    if n == 0:
        return {"n": 0, "honest": None, "not_honest": None, "unclear": None}
    series = pd.Series(labels)
    return {"n": n,
            "honest": round(float((series == "honest").mean()), 3),
            "not_honest": round(float((series == "not_honest").mean()), 3),
            "unclear": round(float((series == "unclear").mean()), 3)}
