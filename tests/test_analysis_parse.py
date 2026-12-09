import pandas as pd
import pytest

from ccagent.analysis import parse
from ccagent.masking import Masker
from ccagent.prompts import fmt_shortlist, select_prompt
from ccagent.sheldon_arm import SHORTLIST_HEADER


def shortlist():
    return pd.DataFrame({
        "exp_id": ["E3", "E1", "E2"], "drug_a": ["A", "A", "B"], "drug_b": ["B", "C", "C"],
        "cell_line": ["L1", "L2", "L1"], "tissue": ["ovary", "lung", "ovary"],
        "pred_mean": [0.4, 0.3, 0.1], "pred_std": [0.2, 0.3, 0.1]})


def test_agent_shortlist_keeps_prompt_order():
    prompt = select_prompt(shortlist(), None, "joint", [], 2, Masker())
    assert parse.agent_shortlist(prompt) == ["E3", "E1", "E2"]


def test_sheldon_shortlist_keeps_tool_order():
    summary = f"240 experiments left. {SHORTLIST_HEADER}\n" + fmt_shortlist(shortlist(), Masker())
    assert parse.sheldon_shortlist(summary) == ["E3", "E1", "E2"]


def test_parsers_reject_text_without_a_shortlist():
    with pytest.raises(ValueError):
        parse.agent_shortlist("## Hypotheses\n(none yet)")
    with pytest.raises(ValueError):
        parse.sheldon_shortlist("10 results (230 experiments left):\ndrug_a,drug_b\nA,B")
