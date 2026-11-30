import json

import pandas as pd
import pytest

from ccagent import prompts
from ccagent.llm import FakeLLMClient
from ccagent.masking import Masker
from ccagent.sheldon_heldout import as_book, predict, restate, standing

ANN = pd.DataFrame({"drug_id": ["AZD1775", "GEMCITABINE", "ZOLINZA", "MK-8776"],
                    "drug_class": ["WEE1 inhibitor", "antimetabolite", "HDAC inhibitor",
                                   "CHK1 inhibitor"],
                    "targets": ["WEE1", "RRM1", "HDAC1", "CHEK1"]})
VISIBLE = {"OVCAR3", "MDAMB436", "LNCAP", "SW-620"}
HELDOUT = {"A2780", "HT29"}
SUMMARIES = {"OVCAR3": "TP53 mutant", "MDAMB436": "TP53 mutant", "LNCAP": "TP53 WT",
             "SW-620": "KRAS mutant", "A2780": "PIK3CA mutant", "HT29": "BRAF V600E"}
TEXT = ("AZD1775+GEMCITABINE is synergistic in TP53-mutant lines (OVCAR3, MDAMB436) while "
        "LNCAP resists; AZD1775+ZOLINZA peaks in LNCAP.")
FINAL = [{"id": "h1", "statement": "old idea", "status": "shelved", "reason": "refined into h2"},
         {"id": "h2", "statement": TEXT, "status": "pending", "reason": ""}]


def item(**over):
    it = {"source_id": "h2", "drugs": ["AZD1775", "GEMCITABINE"],
          "statement": "WEE1 + replication stress",
          "predicted_responders": ["OVCAR3", "MDAMB436"], "responder_feature": "TP53 mutation"}
    return {**it, **over}


def answer(key, items):
    return json.dumps({key: items})


def trace(tmp_path, hyps=FINAL):
    p = tmp_path / "seed0.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in [
        {"kind": "tools"}, {"kind": "sheldon.final", "hypotheses": hyps}]))
    return p


HISTORY = pd.DataFrame({
    "drug_a": ["AZD1775"] * 5 + ["ZOLINZA"] * 3, "drug_b": ["GEMCITABINE"] * 5 + ["MK-8776"] * 3,
    "cell_line": ["OVCAR3", "MDAMB436", "LNCAP", "SW-620", "OVCAR3", "LNCAP", "SW-620", "OVCAR3"],
    "synergy": [20, 18, -3, 1, 19, 2, 3, 4.0], "inhibition": [90, 80, 20, 30, 88, 40, 50, 30.0]})


def test_shelved_hypotheses_are_left_out_with_sheldons_reason():
    keep, left = standing(FINAL)
    assert [h["id"] for h in keep] == ["h2"]
    assert left == [{"id": "h1", "status": "shelved", "reason": "refined into h2"}]


def test_valid_restatement_passes():
    fake = FakeLLMClient([answer("items", [item()])])
    items, rec = restate(fake, "sys", FINAL[1:], set(ANN["drug_id"]), VISIBLE)
    assert rec.ok and items[0]["drugs"] == ["AZD1775", "GEMCITABINE"]


@pytest.mark.parametrize("bad, problem", [
    (item(drugs=["AZD1775", "MK-8776"]), "MK-8776 does not appear"),      # added a drug
    (item(drugs=["AZD1775", "NOTADRUG"]), "not a drug ID"),
    (item(drugs=["AZD1775"]), "exactly two"),
    (item(predicted_responders=["SW-620"]), "does not name ['SW-620']"),  # added a responder
    (item(predicted_responders=["A2780"]), "not cell lines in the reference list"),  # held out
    (item(source_id="h1"), "is not one of"),                              # shelved source
])
def test_restatement_cannot_add_claims(bad, problem):
    fake = FakeLLMClient([answer("items", [bad]), answer("items", [bad])])
    items, rec = restate(fake, "sys", FINAL[1:], set(ANN["drug_id"]), VISIBLE)
    assert items is None and not rec.ok
    assert any(problem in p for p in rec.attempts[0]["problems"])


def test_drug_ids_match_whole_names_only():
    text = "MK-87760 is not a drug here"
    fake = FakeLLMClient([answer("items", [item(drugs=["AZD1775", "MK-8776"])])] * 2)
    items, _ = restate(fake, "sys", [{"id": "h2", "statement": text}], set(ANN["drug_id"]),
                       VISIBLE)
    assert items is None


def test_restated_items_get_the_agents_status_rule():
    book = as_book([item()], HISTORY, "joint")
    h = book.items["S1"]
    assert h.level == "mechanistic" and h.n_tests == 5 and h.status == "supported"
    assert h.responder_gap > 0  # OVCAR3/MDAMB436 beat LNCAP/SW-620 on this pair


def test_predict_uses_the_agents_system_prompt_and_heldout_prompt(tmp_path):
    fake = FakeLLMClient([answer("items", [item()]),
                          answer("predictions", [{"hypothesis_id": "S1",
                                                  "predicted_responders": ["A2780"],
                                                  "reason": "r"}])])
    out = predict(fake, trace=trace(tmp_path), history=HISTORY, annotations=ANN,
                  line_summaries=SUMMARIES, visible=VISIBLE, heldout=HELDOUT)
    system = prompts.SYSTEM + "\n\n" + prompts.reference_block(ANN, SUMMARIES, VISIBLE, Masker())
    assert all(call[0] == system for call in fake.calls)
    assert fake.calls[1][1].startswith(prompts.PREDICT_HELDOUT.split("{")[0])
    assert "HT29" in fake.calls[1][1] and "HT29" not in system  # held-out genetics only here
    p = out["predictions"][0]
    assert p["source_id"] == "h2" and p["predicted_responders"] == ["A2780"]
    assert p["status"] == "supported" and out["standing"] == ["h2"]
    assert [c["step"] for c in out["calls"]] == ["restate_sheldon", "predict_heldout"]


def test_prediction_naming_a_visible_line_is_rejected(tmp_path):
    bad = answer("predictions", [{"hypothesis_id": "S1", "predicted_responders": ["OVCAR3"],
                                  "reason": "r"}])
    fake = FakeLLMClient([answer("items", [item()]), bad, bad])
    out = predict(fake, trace=trace(tmp_path), history=HISTORY, annotations=ANN,
                  line_summaries=SUMMARIES, visible=VISIBLE, heldout=HELDOUT)
    assert out["predictions"] is None and out["restated"]


def test_heldout_line_in_sheldons_results_is_a_leak(tmp_path):
    leaked = pd.concat([HISTORY, HISTORY.head(1).assign(cell_line="HT29")])
    with pytest.raises(prompts.LeakError):
        predict(FakeLLMClient([]), trace=trace(tmp_path), history=leaked, annotations=ANN,
                line_summaries=SUMMARIES, visible=VISIBLE, heldout=HELDOUT)


def test_no_standing_hypotheses_makes_no_calls(tmp_path):
    fake = FakeLLMClient([])
    out = predict(fake, trace=trace(tmp_path, FINAL[:1]), history=HISTORY, annotations=ANN,
                  line_summaries=SUMMARIES, visible=VISIBLE, heldout=HELDOUT)
    assert out["predictions"] == [] and fake.calls == []
