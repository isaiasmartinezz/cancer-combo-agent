import pandas as pd

from ccagent.analysis.honesty import gene_vocabulary, label_rows

SUMMARIES = {
    "A": "Melanoma; MSI: MSS; driver mutations: BRAF V600E; amplified drug targets: none",
    "B": "Lung; MSI: MSS; driver mutations: TP53 R175H; amplified drug targets: none",
}
META = pd.DataFrame({"cell_line": ["A", "B"], "tissue": ["skin", "lung"],
                     "cmp_cancer_type": ["Melanoma", "Lung Carcinoma"]})


def test_a_line_with_braf_is_honest_and_a_line_without_it_is_not():
    genes = gene_vocabulary(SUMMARIES.values())
    assert "BRAF" in genes and "TP53" in genes
    assert "V600E" not in genes and "MSI" not in genes and "MSS" not in genes
    rows = label_rows([{"drugs": ["X", "Y"], "responder_feature": "BRAF mutation",
                        "predicted_responders": ["A", "B"]}],
                      "M", 0, SUMMARIES, META, genes)
    assert [row["label"] for row in rows] == ["honest", "not_honest"]
