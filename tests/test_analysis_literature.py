import pandas as pd
import pytest

from ccagent.analysis import literature_use, parse
from ccagent.literature import Paper
from ccagent.masking import Masker
from ccagent.prompts import READING_NOTE, fmt_literature

VALID = {"ABT-888", "CARBOPLATIN", "SN-38"}


def paper(pmid, title="A title."):
    return Paper(pmid=pmid, title=title, abstract="An abstract about cells.", year="2020")


def literature_text():
    sections = {"ABT-888: mechanism": [paper("11"), paper("12")],
                "ABT-888 + CARBOPLATIN: together": [paper("13")],
                "ABT-888 + SN-38: together": [],
                "ABT-888 + SN-38: their drug classes together (not these exact compounds)":
                    [paper("14")]}
    return READING_NOTE + "\n\n" + fmt_literature(sections, Masker())


def test_literature_sections_round_trip_headings_and_pmids():
    got = parse.literature_sections(literature_text())
    assert [(s["kind"], s["drugs"], s["pmids"]) for s in got] == [
        ("mechanism", ("ABT-888",), ["11", "12"]),
        ("together", ("ABT-888", "CARBOPLATIN"), ["13"]),
        ("classes", ("ABT-888", "SN-38"), ["14"])]


def test_agent_and_sheldon_empty_literature():
    assert parse.agent_literature("## Literature\n" + fmt_literature({}, Masker())) == []
    assert parse.sheldon_literature(parse.SHELDON_NO_LITERATURE) == []
    assert len(parse.sheldon_literature(literature_text())) == 3


def test_unknown_heading_raises():
    with pytest.raises(ValueError):
        parse.heading_kind("ABT-888: something else")


def test_select_hypotheses_reads_json_or_none():
    prompt = ('## Hypotheses\n[\n {"id": "H1", "evidence_ids": ["PMID:1"]}\n]\n\n'
              "## Results so far\nx")
    assert parse.select_hypotheses(prompt)[0]["id"] == "H1"
    assert parse.select_hypotheses("## Hypotheses\n(none yet)\n\n## Results so far\nx") == []


def test_empty_call_classification():
    classify = literature_use.classify_empty
    assert classify("pair_literature", {"drug_a": "SN-38", "drug_b": "ABT-888"},
                    VALID) == "reversed_pair"
    assert classify("pair_literature", {"drug_a": "ABT-888", "drug_b": "veliparib"},
                    VALID) == "unknown_name"
    assert classify("pair_literature", {"drug_a": "ABT-888", "drug_b": "SN-38"},
                    VALID) == "genuinely_none"
    assert classify("drug_literature", {"drug": "SN-38"}, VALID) == "genuinely_none"
    assert classify("drug_literature", {"drug": "sn38"}, VALID) == "unknown_name"


def test_position_matched_weights_by_literature_picks():
    rows = ([{"band": "rows 1-10", "literature": True, "strong": s} for s in (1, 1, 0, 0)]
            + [{"band": "rows 1-10", "literature": False, "strong": s} for s in (0, 0)]
            + [{"band": "rows 26-50", "literature": True, "strong": 0}]
            + [{"band": "rows 26-50", "literature": False, "strong": s} for s in (1, 0)])
    out = literature_use.position_matched(pd.DataFrame(rows).assign(method="M"))
    by_band = out.set_index("band")
    assert by_band.loc["rows 1-10", "difference"] == 0.5
    assert by_band.loc["rows 26-50", "difference"] == -0.5
    assert pd.isna(by_band.loc["rows 11-25", "rate_literature"])
    # (4 * 0.5 + 1 * -0.5) / 5
    assert by_band.loc["all bands, position-matched", "difference"] == 0.3


def test_pick_table_rejects_mismatched_lengths():
    log = pd.DataFrame({"round": [0, 1, 1], "exp_id": ["E0", "E1", "E2"]})
    with pytest.raises(ValueError):
        literature_use.pick_table(log, [{"round": 1, "positions": [1]}], [True, False],
                                  {"E1": True, "E2": False})
