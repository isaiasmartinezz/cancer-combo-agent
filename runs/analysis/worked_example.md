# Worked example: one hypothesis from paper to held-out test

Agent with literature, seed 1, hypothesis H7. Chosen as the clearest illustration among
mechanistic hypotheses that cite papers, found strong combinations and made a held-out
prediction. It is the best case, not a typical one: the average held-out gap is +2 to +4
percentile points for the agent and +11 for SHELDON.

## 1. Papers it read (round 2)
- PMID 20107315 (2010): the WEE1 inhibitor MK-1775 (AZD1775) enhances the anti-tumour effect of
  DNA-damaging agents.
- PMID 38519399 (2024): adavosertib (AZD1775) for p53-mutated gallbladder cancer through
  synthetic lethality.
- PMID 41491222 (2026): targeting the DNA damage response prevents regrowth of
  organoids after mitomycin C.

## 2. Hypothesis (round 2, mechanistic)
"AZD1775 and MITOMYCINE will score high in TP53-mutant or p53-deficient cell lines because WEE1
inhibition abrogates the G2/M checkpoint and forces cells with mitomycin C-induced DNA damage
into lethal mitosis."
Responder feature: TP53 missense mutation (10 visible lines named).

## 3. Critique
- Round 2, keep: all ten named lines carry TP53 missense mutations and the papers support it.
- Round 9, revise: the papers support p53-deficient cells broadly, not only missense mutants.
- Round 13, keep: the pair averages the 80th percentile across the lines tested so far.

## 4. Experiments it chose (8 under this hypothesis)
| Round | Cell line | Synergy | Inhibition | Strong |
|---|---|---|---|---|
| 2 | VCAP | 3.2 | 61.3 | no |
| 6 | HT144 | 1.5 | 58.3 | no |
| 8 | ES2 | 6.7 | 70.6 | yes |
| 11 | A2058 | 12.8 | 88.9 | yes |
| 11 | CAOV3 | 11.9 | 90.3 | yes |
| 12 | A375 | 11.0 | 67.8 | yes |
| 12 | SKMES1 | -2.0 | 80.8 | no |
| 20 | SK-OV-3 | 2.0 | 67.3 | no |
4 of 8 strong (the screen-wide rate is 5%). Status: supported from round 12.

## 5. Held-out prediction (after the run, genetics only)
Predicted responders among the 10 unseen lines: HT29, NCIH23, SKMEL30, "because they carry TP53
missense mutations (R273H, M246I, R273H)".

Truth for this pair in the 10 held-out lines (value = smaller of the within-line synergy and
inhibition percentiles):

| Held-out line | Value | Strong | Predicted |
|---|---|---|---|
| HT29 | 0.97 | yes | yes |
| NCIH23 | 0.90 | yes | yes |
| SKMEL30 | 0.87 | yes | yes |
| LOVO | 0.82 | no | |
| RPMI7951 | 0.70 | no | |
| ZR751 | 0.63 | no | |
| A2780 | 0.59 | no | |
| NCIH520 | 0.57 | no | |
| KPL1 | 0.25 | no | |
| UWB1289+BRCA1 | 0.21 | no | |

The three predicted lines are exactly the top three of ten and the only strong ones: gap +0.375
(predicted mean 0.91 minus the other seven's 0.54).

Sources: runs/agent/agent_real_none_joint_seed1{.csv, _hypotheses.json,
_heldout_predictions.json}; held-out truth from ccagent/heldout_eval.py.

---

# Worked example 2: SHELDON, seed 1, gemcitabine + MK-8776 (poster example from Dec 2)

Chosen as SHELDON's clearest held-out prediction with five named lines (largest gap among them).
It is the best case, not a typical one: SHELDON's average gap is +10.9 percentile points.

- Held-out prediction S5 (from SHELDON hypothesis h28): "Crosslinker-free RNR and CHK1 co-blockade
  with GEMCITABINE and MK-8776 achieves super-additive Loewe synergy and greater than 73% growth
  inhibition." Responder feature: "TP53/DDR-altered, BRAF+PTEN melanoma, or pathway-WT
  mesothelioma".
- During the run: 9 experiments on this pair (rounds 20, 26, 27), 5 strong (OVCAR3, VCAP,
  MDAMB436, A2058, UACC62). pair_literature returned 2 abstracts (PMID 32135247, 25605849).
- Predicted hidden lines: HT29, NCIH23, NCIH520, RPMI7951, UWB1289+BRCA1.
- Truth in the 10 hidden lines: strong in HT29, NCIH520, RPMI7951, UWB1289+BRCA1 (predicted) and
  SKMEL30 (not predicted); not strong in NCIH23 (predicted), A2780, KPL1, LOVO, ZR751.
  4 of 5 predicted strong against 1 of the other 5; gap +0.356.

Sources: runs/sheldon/sheldon_real_joint_seed1_heldout_predictions.json, sheldon_joint_seed1.csv,
the seed 1 retrievals; held-out truth from ccagent/heldout_eval.py.
