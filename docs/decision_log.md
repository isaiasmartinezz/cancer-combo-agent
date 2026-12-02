# Decision log

One entry per design choice: what was decided, why, and what it replaces. Newest last.

## 2026-11-25: Rebuild in a fresh repository
**Decision:** The project is rebuilt step by step in this repository. The earlier repository (CS224V_Final_Project) is treated as "iteration 1": a reference for design and results, not a source to copy from.
**Why:** Iteration 1 grew fast. Rebuilding lets every piece be re-derived, tested, and documented on purpose.

## 2026-11-25: No real model calls until explicitly enabled
**Decision:** All code talks to a model through one interface (`ccagent/llm`). The default is an offline fake. A real client needs both the `--allow-llm` flag and an API key in the environment. Tests block network access entirely.
**Why:** Keeps cost and leakage risks out of development, and makes every test reproducible.

## 2026-11-25: Data source = DrugComb v1.5 (Zenodo mirror)
**Decision:** The O'Neil 2016 screen is taken from DrugComb v1.5 `summary_v_1_5.csv` (Zenodo record 15235991), keeping rows with `study_name == "ONEIL"`. Details in `docs/data_sources.md`.
**Why:** Same source as iteration 1, so results stay comparable. drugcomb.org itself was unreachable when the data was first fetched.

## 2026-11-25: Drug IDs and names
**Decision:** Drugs keep the screen's IDs (e.g. ZOLINZA, MK-4827) as their key. `data/reference/drugs.csv` adds a generic name (vorinostat, niraparib) for literature search.
**Why:** The IDs match the source data and iteration 1. Generic names find far more literature than internal codes.

## 2026-11-25: Replicates averaged, spread kept
**Decision:** Replicates of the same experiment are averaged (as in iteration 1). The replicate standard deviation of Loewe synergy and of inhibition is kept.
**Why:** The spread shows how noisy a single "strong" label is (median Loewe SD 2.4).

## 2026-11-25: Duplicate screening runs averaged and flagged
**Decision:** 315 experiments screened in two runs are averaged like the rest and flagged in `duplicate_screen`. The main result is to be rerun without them as a sensitivity check.
**Why:** The second run reads systematically lower (see `docs/data_sources.md`). Averaging keeps the dataset identical to iteration 1, and the flag makes the check possible.

## 2026-11-25: Same held-out cell lines as iteration 1
**Decision:** The held-out procedure (10 lines, stratified by tissue, seed 2026) is reimplemented. The build fails if it stops reproducing the committed list.
**Why:** Keeps the mechanism test comparable with iteration 1.

## 2026-11-25: Targets from ChEMBL, not DrugComb
**Decision:** DrugComb's target-name columns are dropped.
**Why:** They contain implausible targets (for example, thrombopoietin for 5-FU).

## 2026-11-25: Lab, loop, and "strong" label rebuilt; verified against iteration 1
**Decision:** `ccagent/lab.py` is the only way to learn outcomes. It hides held-out lines and refuses repeats, overspending, and unknown IDs, and it returns only synergy (Loewe) and inhibition. It has no method that reveals untested outcomes; evaluation (`ccagent/evaluation.py`) reads the data separately. `ccagent/loop.py` runs every method under the same rules: 250 experiments, batches of 10, the same random first batch per seed. `ccagent/strong.py` keeps the definition agreed with the research team (top 10% Loewe AND CSS cutoff giving 5%, ranked within cell line; secondary: same rule over all experiments).
**Check:** Random selection reproduces iteration 1 exactly for seeds 0 to 4: the same 250 picks, the same strong flags, and the same counts (11, 8, 8, 16, 10). `tests/test_reproduce.py` locks this in.

## 2026-11-25: Drug annotations: fetched, curated, and signed off as three separate tables
**Decision:** `scripts/fetch_drug_annotations.py` re-fetches structures (PubChem) and targets/mechanisms (ChEMBL) with iteration 1's matching rules: exact name, then exact synonym, then PubChem's ChEMBL cross-reference, never free-text search. Mechanisms are looked up by parent compound. The result is committed as `drug_annotations_fetched.csv` with its fetch date. Manual choices live in `data/reference/drug_curation.csv`, each with a source: plain-words drug class, and targets/mechanism from cited abstracts for the 4 drugs ChEMBL lacks (GELDANAMYCIN, L778123, MK-4541, MRK-003). Literature can only fill a drug with no ChEMBL mechanism; the build refuses otherwise. `drug_signoff.csv` records Isaias's review of each row (pending / ok / fixed, reviewer, date).
**Why:** Every value is traceable to a database or a citation, manual choices are reviewable as data instead of code, and no annotation counts as checked until a person has read it. In iteration 1 all 38 rows were still "needs sign-off".
**Known gap:** the 4 literature drugs have no target gene symbols (ChEMBL has none), so expression features are unknown for them.

## 2026-11-25: Drug annotation review
**Decision:** The 38 annotations were reviewed by an AI check: the 4 literature-sourced drugs against their 8 cited abstracts, the 3 indirect ChEMBL matches against the fetched records, and the rest for name/ID consistency plus standard pharmacology. `drug_signoff.csv` records this as "AI check, not yet confirmed by a person" until Isaias confirms.
**Changed:** L778123's mechanism no longer says it "blocks Ras prenylation"; PMID 12479371 found no K-Ras prenylation inhibition in patients.
**Open:** PACLITAXEL stays pending. "Tubulin inhibitor" (ChEMBL's wording) does not distinguish microtubule stabilizers (taxanes) from destabilizers (vinca alkaloids); a cited wording should replace it before agent runs.

## 2026-11-25: Cell-line genetics rebuilt; matching decisions moved to data
**Decision:** Automatic matching to Cell Model Passports needs a unique name match and agreeing tissue. The 4 lines that need judgment live in `data/reference/cell_line_overrides.csv` with reasons. Each override states the CMP model name it expects, so a changed CMP release fails the build instead of silently changing genetics. Features: driver-mutation panel (genes mutated in at least 3 of our lines, plus mutated drug targets), amplification/deletion of drug-target genes, mean target-gene expression per line and drug, and a one-line summary per line for the LLM.
**Check:** With the Nov 13 CMP files, every feature value, missing-value pattern, and summary is identical to iteration 1.
**Known limitation:** For drugs whose ChEMBL target is a large complex (metformin: 51 genes; bortezomib: 38), "target expression" averages over every subunit. To be revisited in the response-model step.

## 2026-11-25: Response model and baselines rebuilt
**Decision:** The response model is a random forest (100 trees, `max_features` 0.3), retrained from scratch each round; the uncertainty is the spread across trees. Features: both drugs' Morgan fingerprints (radius 2, 256 bits), ChEMBL target multi-hot, and drug identity, all summed over the pair so order cannot matter; plus cell-line identity, tissue, Cell Model Passports genetics, and the smaller and larger of the two drugs' target-gene expression in that line. Methods: `uncertainty` (highest spread), `bo` (highest predicted value + kappa x spread, kappa = 1.0), and `shortlist_random` (10 at random from the agent's own 50-candidate shortlist).
**Why the shortlist matters:** the shortlist is ordered by the same score BO uses, so its first 10 rows *are* BO's batch. The agent picks from that same list, which makes "agent vs BO" and "agent vs random-from-shortlist" a fair pair of comparisons rather than a comparison of different candidate pools. A test locks this property in.
**Check:** Run against iteration 1's code in one environment, the rebuilt code makes identical picks and identical strong flags (bo and uncertainty, seed 0).

## 2026-11-25: Library versions pinned; iteration 1's numbers depend on them
**Decision:** `requirements.txt` pins numpy, pandas, scipy, scikit-learn and rdkit to the versions that produced the reported results (scikit-learn 1.9.1).
**Why:** The random forest's output changes with the scikit-learn version. Run under scikit-learn 1.7.2, iteration 1's *own* code gives 30 strong combinations for BO on seed 0 instead of the reported 40, and 27 instead of 16 for uncertainty sampling. The code is unchanged; only the library differs. Any reported number is therefore tied to the pinned environment, and the write-up should say which versions were used.
**Open:** confirm on the recording machine (scikit-learn 1.9.1) that the rebuilt baselines reproduce 10.6 / 15.4 / 45.2 / 47.2 across seeds 0-4.

## 2026-11-26: Baselines reproduce iteration 1 exactly
**Result:** On the recording machine (scikit-learn 1.9.1), all four methods reproduce iteration 1 seed for seed, not just on average: random 11, 8, 8, 16, 10; uncertainty 16, 11, 19, 19, 12; BO 40, 41, 43, 51, 61; random-from-shortlist 62, 25, 58, 41, 40. The genetics also rebuild identically from a fresh Cell Model Passports download, so the pipeline is verified end to end from its live sources.

## 2026-11-26: Spread reported as the sample standard deviation
**Decision:** Variation across seeds is reported with the sample standard deviation (dividing by n-1), not the population one (dividing by n) that iteration 1 used.
**Effect on reported numbers:** random 2.9 -> 3.3, uncertainty 3.4 -> 3.8, BO 7.9 -> 8.8, random-from-shortlist 13.4 -> 15.0. The means are unchanged. The Nov 13 and Nov 20 updates to the research team quote the old figures, so the write-up should state the convention.
**Why:** With 5 runs, dividing by n understates how much the result varies between seeds. The wider figures also make the headline comparison plainer: BO (47.2 +/- 8.8) and random-from-shortlist (45.2 +/- 15.0) are indistinguishable, so the shortlist, not the optimizer's ranking, is doing most of the work.

## 2026-11-26: Agent literature layer (`ccagent/literature.py`)
**Decision:** PubMed (E-utilities, relevance order) behind a disk cache, and a separate filter for what the agent may see: papers with an abstract, one per title, none matching `data/reference/excluded_sources.txt` (the O'Neil paper by PMID and DOI, papers naming O'Neil, the Merck screen or DrugComb, and computational synergy-prediction papers). Drugs are searched by their dataset ID and generic name (`drugs.csv`). Single-drug search uses title matches first, topped up from abstract matches.
**Offline by default:** a cache miss raises an error unless the caller passes `allow_network=True`, which only the prefetch step does. An agent run therefore never reaches the internet and always sees the same papers.
**Why:** Same retrieval and exclusion rules as iteration 1, so the two existing agent runs stay comparable, and a fixed cache makes reruns reproducible. Every exclusion is logged with its rule, for the run audit.
**Check:** Over iteration 1's 331 cached searches, the rebuilt filter keeps exactly the same papers in the same order as iteration 1's code (643 papers; 4 distinct papers excluded).

## 2026-11-26: Hypothesis list with size limits (`ccagent/hypotheses.py`)
**Decision:** Every hypothesis is stored, but each round the model sees a bounded slice: at most 6 new hypotheses accepted, 12 active ones shown (about drugs on the shortlist, supported first), 6 one-line reminders of failed ideas, and 8 sent to critique (new ones first, then ones with new results since their last critique). The book assigns hypothesis IDs itself. Status comes from returned results only: mean percentile, on the method's target, of the experiments a hypothesis covers; fewer than 2 tests = open, >= 0.65 supported, <= 0.35 refuted. Iteration 1's untuned cutoffs are kept for comparability.
**Why:** Iteration 1's first version showed and critiqued every hypothesis every round (100+ by the end), so prompts grew from about 12k to 43k tokens and runs cost $6-8. Because at most 6 new hypotheses are accepted and 8 are critiqued, every new hypothesis is critiqued before a pick can cite it.
**Check:** Replaying iteration 1's four real agent runs (490 hypotheses) through the rebuilt list gives the same IDs, statuses, test counts, scores and responder gaps for every hypothesis. For the two runs with iteration 1's size limits, it also picks exactly the hypotheses iteration 1 sent to critique in every round. The two earlier unlimited runs differ there, as expected.

## 2026-11-26: Agent prompts, answer checks, and masked names (`ccagent/prompts.py`, `steps.py`, `masking.py`)
**Decision:** The model gets one fixed reference block per run (every drug's class and targets; genetics of the visible cell lines only) and three task prompts (hypothesize, critique, select). It answers in JSON. Code checks what a format cannot: cited IDs were shown, drugs and cell lines are on the shortlist, mechanistic hypotheses name responder lines, one verdict per critiqued hypothesis, exactly k distinct shortlist IDs. A failed answer gets one retry with its problems listed. After a second failure, hypothesize and critique add nothing that round, and select falls back to the shortlist's first k rows, which is BO's batch.
**Leakage controls, each with a test:** the results section is built from a fixed list of returned columns plus the target, so strong flags, cutoffs or hidden values cannot reach a prompt even if a caller passes them; prompt building refuses any shortlist or results table containing a held-out line; the reference block lists visible lines only.
**Masked-name ablation:** every name a drug goes by (dataset ID, DrugComb name, generic name, ChEMBL name) becomes "Drug NN", in tables and in literature text. Codes are shuffled with a fixed seed so they carry no alphabetical hint. Answers are unmasked at the boundary, so stored hypotheses and run logs use real IDs. Known limit: a brand name or synonym not in the tables can still slip through an abstract.
**Changed from iteration 1:** a pick that cites a hypothesis not covering its drug pair is logged as statistical, not mechanistic or cross-cancer. In iteration 1's two size-limited runs this affects 3 and 15 of 240 picks.
**Check:** On all 303 real model answers logged by iteration 1's four agent runs, the rebuilt checks accept and reject exactly the same answers as iteration 1's checks did (19 rejected on the first attempt).

## 2026-11-26: The agent as a chooser in the shared loop (`ccagent/agent.py`)
**Decision:** The agent is one more chooser for `run_selection`, so it runs under exactly the same rules as the baselines (shared first batch, 25 batches of 10, the lab's checks). Each round: shortlist (the same `make_shortlist` call, model and settings as the random-from-shortlist control), cached literature for the first 3 distinct drug pairs on the shortlist (2 mechanism papers per drug, 2 papers on the pair), hypothesize, critique, select. Ablations: `no_literature`, `no_critique`, `masked_names`. Every model call (prompt, answer, problems, tokens, cost) is kept for the run's call log, and the hypothesis list is saved with its event history.
**Literature cache:** `scripts/prefetch_literature.py` fetches every search the agent can make (38 drugs, every drug pair in the screen) once; agent runs then read the cache only.
**Check:** With a scripted model that always selects the shortlist's first 10 rows, the agent reproduces BO pick for pick on seeds 0-4 of the real data (same 250 experiments in the same order; 40, 41, 43, 51, 61 strong). This shows the agent and the baselines see the same candidates, and that any difference in a real run comes from the model's choices. Offline tests repeat the check on a synthetic lab for every ablation, and check that held-out lines and outcome labels never reach a prompt, that masked runs show no drug names, that the shown hypotheses stay capped, and that unusable answers fall back to BO.
**Literature check:** After the prefetch (38 drugs, 583 drug pairs, 624 cached searches; 4 excluded papers seen), the same scripted run with literature on, and with masked names, again reproduces BO on seeds 0-4, with literature in every hypothesize prompt and no cache misses.
**Found:** in masked runs, brand names not in the names table slip through abstracts: Tarceva (erlotinib), Taxol (paclitaxel) and Adriamycin (doxorubicin) appear in 80, 62 and 48 prompts over five seeds. The masked-name ablation is not valid until these are masked too.

## 2026-11-26: Masked names cover every listed synonym (`ccagent/data/synonyms.py`, `scripts/fetch_drug_synonyms.py`)
**Decision:** The masked-name ablation masks every name PubChem lists for the drug's CID and every name ChEMBL lists for the parent molecule and all its salt forms (`data/reference/drug_synonyms.csv`, fetched 2026-11-26, each name with its source). ChEMBL's salt forms are needed because brand names are often filed under the salt: Tarceva is erlotinib hydrochloride, a different PubChem CID from erlotinib. Dropped, with the reason recorded: names under 4 characters, bare numbers, names listed for two of our drugs (none), and phrases that contain a shorter name of the same drug (for example "CHK1 inhibitor MK-8776", so "CHK1 inhibitor" stays visible). 4,261 names kept, 1,365 dropped.
**Also fixed:** a name joined to another word by a hyphen ("paclitaxel-loaded", "Adavosertib-encapsulated") was not masked, because the word-boundary rule treated hyphens as part of the word. Boundaries are now letters and digits only; "PSN-389" still does not match "SN-38".
**Check:** Over five scripted masked runs, no generic name, dataset ID or common brand name appears anywhere in a prompt, even as a raw substring, except inside one related compound's name (17-O-demethylgeldanamycin, 4 prompts). The masked run still reproduces BO on seeds 0-4. Four kept names are also English words (ASTA, Vespid, Taxus, TAXUS); masking them costs nothing.

## 2026-11-26: Real model client, spend log, and budget cap (`ccagent/llm/real.py`, `settings.py`)
**Decision:** The real client is reachable only through the existing gate (`--allow-llm` plus `LLM_API_KEY`) and additionally refuses to start until `AGENT_MODEL` is set in `ccagent/llm/settings.py`, so the model choice has to be made and recorded before any real run. Each call sends the fixed system prompt (instructions plus reference block) as a cached prefix, uses adaptive thinking at a fixed effort, asks for the step's JSON schema (code still checks everything a schema cannot), and opts into the API's server-side fallback for requests a safety classifier declines. A declined or truncated answer is treated as invalid, so the step retries once and then falls back like any other bad answer. The model that actually answered is logged with every call.
**Spend:** every real call is priced from its token counts and appended to `runs/llm_spend.jsonl`. A call is refused once the logged total reaches the budget ($30, the study budget set in iteration 1), and `run_agent` skips a seed whose expected cost (default $3) would pass it. An answer from a model not in the price table is priced at the highest list price, so spend is never undercounted.
**Check:** tested against a stand-in for the provider SDK (request shape, cost arithmetic including cache reads and writes, refusal handling, fallback logging, budget stop, ledger summed across runs). The provider SDK is pinned in `requirements.txt` but not installed in the development environment; no real call has been made.

## 2026-11-26: Agent model fixed: Claude Sonnet 5.5, effort medium
**Decision (Isaias):** every real agent run uses `claude-sonnet-5-5` with adaptive thinking at effort `medium`, set once in `ccagent/llm/settings.py`.
**Why:** It is the setting iteration 1's two agent runs used, so they stay comparable, and at about $2-3 per run with the hypothesis cap, five seeds on two arms fits the $30 budget. If the model or effort ever changes, every earlier agent result is rerun.

## 2026-11-27: SHELDON added as a method arm (Isaias)
**Decision (Isaias):** SHELDON (Joshi, Shethia & Lam 2026; stanford-oval/sheldon, release 7fbf027) runs as a further method on the same simulated lab, registered as the SHELDON benchmark `oneil-combo` (`ccagent/sheldon_arm.py`, `scripts/run_sheldon.py`). This reverses the handoff's note that SHELDON was dropped.
**Why:** It is a published hypothesis-and-observation search harness, so it tests whether a general scientific-reasoning loop does as well as our purpose-built agent with the same information.

## 2026-11-27: SHELDON gets the agent's information as tools, and nothing else
**Decision:** SHELDON sees the shared first batch in its task and has seven tools: the same 50-candidate shortlist (BO order, same response model), run up to 10 experiments from the latest shortlist, the agent's results summary, drug class/targets, genetics for visible lines, and the agent's cached literature (2 papers per drug or pair query). SHELDON's web search, web fetch and shell are removed (`probes = []`, checked when the config is built).
**Why:** The comparison is about how the information is used, not what is available. Restricting picks to the current shortlist keeps SHELDON's choice set the same as the agent's; a free-text literature search was not offered because it would reach papers outside the leakage-filtered cache.
**Check:** a scripted SHELDON that runs the shortlist's first 10 each time reproduces BO pick for pick on a synthetic lab; refused calls spend no budget; held-out lines and outcome labels appear in no tool output.

## 2026-11-27: SHELDON runs at the agent's model and effort, priced at list
**Decision:** SHELDON's tables predate Sonnet 5.5, so without a fix it would send no effort setting (the model then runs at its default, high) and price calls at its fallback rate ($2.50/$15). A subclass of SHELDON's client sets adaptive thinking and effort `medium` for our model, and the list price ($2/$10) is added; SHELDON's own code is not edited. Its `cache_control` field is passed through `extra_body` because the SDK's `parse()` does not accept it.
**Why:** Same model and setting as the agent, or the two arms are not comparable. Iteration 1 found and fixed the same two gaps (re-derived here from SHELDON's source).

## 2026-11-27: SHELDON runs until the experiment budget is spent
**Decision:** The round cap is 40 and the loop stops when the 250 experiments are used (SHELDON's `objective_exhausted`), on a per-seed dollar cap, or when SHELDON has nothing left to test. Spend is recorded in the shared spend log at list prices, so the $30 budget counts it.
**Why:** Iteration 1's single SHELDON run stopped at its 8-round cap after 118 of 250 experiments (20 strong, $3.91), so it was not comparable with methods that used all 250. Where a run still stops early, it is reported with the experiments it used.

## 2026-11-27: Held-out prediction step added to the agent
**Decision:** after the 250th experiment, the agent makes one more call: for every mechanistic hypothesis still standing, which held-out lines should respond, from their names, tissue and genetics only (`AgentChooser.predict_heldout`, saved as `_heldout_predictions.json`). Same checks as the other steps (one prediction per hypothesis, held-out lines only, one retry). The masked arm sees codes, not drug names.
**Why:** the plan's mechanism test (section 9.3) needs these predictions from every real run; adding them later would mean paying for the runs twice. It is the only prompt that names a held-out line, and it comes after the last pick, so it cannot affect selection.

## 2026-11-27: Literature design v3 (Isaias asked to improve the literature arm)
**Diagnosis (iteration 1, seed 0, literature arm against no literature):** with literature, 63% of hypothesis drug mentions were famous drugs, against 36% without; picks on famous pairs hit 17% against 47% for the no-literature arm's obscure pairs. Every drug got two mechanism papers, so the gap is not missing drug papers: papers naming *both* drugs averaged 2.0 per famous pair, 1.3 per mixed pair and 0.25 per pair of research compounds, and 53 of 288 mechanism papers were approval notices, pharmacokinetics or formulation papers.
**Decision:** three changes to what the literature arm sees, none tuned on any score:
1. *Class evidence:* when fewer than 2 papers name both drugs, the rest are papers on the two drug classes used together (class terms in `data/reference/drug_class_terms.csv`, taken from each drug's annotated class wording; drugs whose class is too general, e.g. mitomycin, are searched by name only; paclitaxel uses "taxane" only, since "tubulin inhibitor" would also match the vinca alkaloids). Labelled "their drug classes together (not these exact compounds)".
2. *Low-information titles dropped* (approval notices, pharmacokinetics, bioequivalence, formulations, errata), logged separately from leakage exclusions.
3. *Rotation:* a pair that got literature waits two rounds before getting it again, so evidence spreads over the shortlist instead of re-reading the top pairs.
Plus a reading note shown with the literature: publication volume reflects how much a drug is studied, not how well it combines; the lab's results outweigh papers.
**Why:** the literature arm was steering toward drugs that are written about, not drugs that combine well in this screen. The no-literature arm's prompts are unchanged, so with versus without literature still isolates the literature.
**Caveat for the report:** the diagnosis used iteration 1's seed 0, which is also one of the five test seeds. No setting was chosen by its score, but the report should say the design was motivated by seed 0 and give the per-seed results. SHELDON's pair tool gets the same class top-up and reading note.

## 2026-11-27: Drug annotations confirmed by a person
**Decision (Isaias):** Isaias reviewed the annotations and confirmed them; `drug_signoff.csv` now records Isaias as reviewer for all 38 rows (37 ok, 1 fixed), and `drug_annotations.csv` was rebuilt from it. Paclitaxel was the last one: its class already reads "taxane" (ATC L01CD01), which separates the microtubule stabilizer from the vinca alkaloids (destabilizers, ATC L01CA), so it was marked ok with the wording unchanged. The literature class search uses "taxane" only, since "tubulin inhibitor" would also match the vinca alkaloids.
**Why:** the handoff recorded the annotations as AI-checked only; the report can now say they were checked by a person.

## 2026-11-27: Iteration 1's agent and SHELDON runs reported as pilot results
**Decision (Isaias):** iteration 1's seed-0 agent runs (v1 and v2 memory, with and without literature) and its SHELDON run are kept and reported as pilot results, labelled as an earlier code version, not pooled with the new runs. No money is spent rerunning them.
**Why:** they cost about $22 and motivated the literature v3 design; they are a different code version and library environment, so they inform the story but not the headline comparison.

## 2026-11-27: SHELDON stays in, following the original plan (Isaias)
**Decision (Isaias):** SHELDON is part of the project as in the Nov 2 plan; the handoff's "dropped" note is set aside.

## 2026-11-27: kappa = 1 re-confirmed on the practice seeds
**Result:** BO swept over kappa on seeds 100–104 in the pinned environment (`runs/tuning/`): kappa 0 → 41.4 ± 18.6, 0.5 → 36.2 ± 9.3, **1 → 43.6 ± 12.1**, 2 → 30.4 ± 8.7, 4 → 17.0 ± 5.4 strong (primary definition, sample SD). Identical to iteration 1's tuning means.
**Decision:** keep kappa = 1. It is tuned on seeds never used for reporting (0–4). kappa 0 is close (41.4) but far noisier; the choice is not sensitive enough to change any conclusion.

## 2026-11-27: Abstracts shown from their end; result numbers rounded (Isaias)
**Decision (Isaias):** each paper now shows its title plus the last 800 characters of its abstract, starting at a sentence boundary (`prompts.excerpt`), instead of the first 400. Synergy, inhibition and joint scores in result tables are printed to 3 decimals (`prompts.rounded`), in every arm and in SHELDON's tool output; ranking still uses full precision.
**Why:** the median cached abstract is 1,666 characters and usually opens with background. Finding-type wording ("we found", "results show", "significantly", "synergistic", "in conclusion") appears in the first 400 characters of 12% of the 2,665 cached abstracts, the last 400 of 32%, the last 800 of 45%, and anywhere in 55%. The last 800 shows most of what the full abstract would, at about $0.13 more per literature seed; full abstracts (~$0.46 more per seed) would make papers about 80% of each prompt, which pushes toward the over-reliance on literature seen in the pilot. Measured on the cache, not tuned on any score; part of literature v3. Rounding only shortens text (replicate noise is ~2.4 synergy points).
**Effect:** the literature arm's round-2 hypothesize prompt grows from about 12.9k to 17.5k characters; the no-literature arm changes only by rounding.

## 2026-11-27: Predicted responders: any visible line, a named feature, at most half (Isaias)
**Decision (Isaias):** a mechanistic hypothesis may name any of the 29 visible cell lines as predicted responders (before, only lines on that round's shortlist). It must also name the `responder_feature` the responders share (a genetic or tissue feature, e.g. "BRAF V600E"), and it may name at most half the lines it chooses from: 14 of 29 in the run, 5 of 10 in the held-out prediction (`hypotheses.max_responders`). The prompt says a line with unknown genetics fits only a tissue feature. Held-out lines still cannot be named during the run. The 10 picks per round still come only from the shortlist.
**Why:** in the rendered round-2 prompt the 50 shortlist rows covered only 4 lines (HT144 35, LNCAP 11, A2058 2, UACC62 1), so choosing responders was barely a choice, echoed BO's ranking, and left lines that fit the mechanism counted as non-responders in the in-run responder gap. Widening the choice makes the in-run test and the held-out test ask the same question. The named feature and the cap stop hedging without cutting real mechanisms short: a fixed small cap was ruled out because common features are common (TP53 is mutated in about 15 of the 29 visible lines, BRAF V600E in 6, KRAS in 5).
**For the report:** an offline check, at no cost, of whether each named responder's genetics actually show the stated feature; report the average number of responders per hypothesis.

## 2026-11-27: Critique may reword or drop, never re-fit (Isaias)
**Decision (Isaias):** a "revise" verdict changes only the statement; the hypothesis keeps its ID, drugs, level, responders, responder feature and score. Status (supported / refuted) comes from results alone; critique can drop a hypothesis but never support one.
**Why:** the score depends only on results for the hypothesis's drugs, so rewording does not make it unfair; letting critique redraw the responder list after seeing which lines did well would inflate the in-run responder gap. A wrong responder list is fixed by dropping and proposing anew.
**For the report:** the in-run responder gap uses results the model may already have seen, so it is a consistency check; the held-out prediction is the clean mechanism test. Report keep / revise / drop rates per arm; the no_critique ablation measures whether self-critique helps.

## 2026-11-27: A failed critique lets nothing through (Isaias)
**Decision (Isaias):** if the critique answer fails twice, the hypotheses it was judging count as not judged: their critique marker is restored, a never-critiqued hypothesis cannot be cited in select, and it is first in line (after that round's new ones) for the next critique. In the no_critique ablation every hypothesis stays citable, as before.
**Why:** before, a failed critique left that round's new hypotheses citable without ever being checked, and marked them as judged so they were not checked later either. That broke the rule that every hypothesis is critiqued before it can be cited, and would have blurred the comparison with the no_critique arm. Found in the design review; no real calls had been made.
**For the report:** count critique failures per arm alongside the select fallback rate.

## 2026-11-27: Select step kept without an explore cap or diversity rule (Isaias)
**Decision (Isaias):** the select step is unchanged: no limit on "explore" picks and no rule on how many distinct pairs or lines a batch covers.
**Why:** a cap would hide whether the agent actually uses its hypotheses; concentrating on a working pair is a legitimate strategy (BO does it).
**For the report:** per arm, the share of picks that test a hypothesis vs explore, distinct pairs picked, and picks by final explanation level after downgrades.

## 2026-11-27: A hypothesis needs 4 covered experiments before it gets a status (Isaias)
**Decision (Isaias):** `MIN_TESTS` goes from 2 (iteration 1) to 4. The 0.65 / 0.35 cutoffs stay as they are, untuned. One-drug hypotheses stay allowed.
**Why:** simulating hypotheses with no real effect (each covered result at a random rank), 2 tests label one supported 25% of the time and refuted 24%; 3 tests 19% each; 4 tests 16%; 6 tests 10%; 10 tests 5%. Status decides what is shown first and what goes on the "do not repeat" list, so at 2 a quarter of no-effect ideas were promoted and a quarter banned by luck. 4 is reachable within a round or two for one-drug hypotheses and after four lines for a pair; higher would leave most pair hypotheses open all run. Computed from the rule itself, not tuned on any result; the cutoffs are not tuned because that would need real runs and would fit to the test.
**For the report:** status is relative to the run's own results (the bar rises as picks improve), which avoids using unseen results; report the one-drug vs two-drug share per arm; the iteration-1 pilot used 2.

## 2026-11-27: Held-out cell lines redacted from paper text; no date cutoff (Isaias)
**Decision (Isaias):** every paper the agent or SHELDON sees has held-out line names replaced with "[another cell line]" (`Literature(hide_lines=...)`, any spelling: HT-29, NCI-H23 or H23, ZR-75-1, UWB1289 + BRCA1...). A guard (`prompts.check_papers`) refuses any paper text that still names one. Text the model writes itself is not checked, since it may name a well-known line from its own training. No publication-date cutoff.
**Why:** the held-out test is meant to use genetics only, but the existing guard checked only result tables. In the cache, after the leakage exclusions, 69 papers name two or more screen drugs and a screen cell line, 29 of them a held-out line (e.g. a 2007 sorafenib + vinorelbine paper in NCI-H460 and NCI-H23). These are independent lab work, legitimate for visible lines but not for held-out ones. A date cutoff would not fix it: 30 of the 69 are from 2016 or earlier. The pattern matched 105 mentions in the 2,683 cached papers (A2780 54, HT29 45, LoVo 3, NCI-H23 2, ZR-75-1 1), all checked to be real cell-line mentions; a full 24-round offline run on seed 0 showed 2 papers that needed it.
**For the report (limitations):** the model's own training may include published results for held-out lines; that cannot be controlled and applies to every arm alike.

## 2026-11-27: Primary comparisons named before any real run (Isaias)
**Decision (Isaias):** the two primary comparisons are (1) agent vs BO and (2) agent vs no-literature, on strong finds under the primary definition (joint_within_line), each reported as the per-seed paired difference over seeds 0–4 with its range. No significance is claimed where five seeds cannot support it. All other comparisons (no_critique, masked_names, SHELDON, the other strong definitions) are secondary.
**Why:** between-seed spread is 9–15 strong finds (BO ± 8.8, random-from-shortlist ± 15.0), so with 5 seeds only differences of roughly 20–25 are reliably detectable, and the masked arm (3 seeds) can barely detect any. Naming the primary comparisons now keeps the analysis from being chosen after seeing results.
**Process measures** (many units per arm, so well powered): famous-drug share of hypotheses (pilot: 63% with literature vs 36% without), mechanistic share, citations per hypothesis, share of picks testing a hypothesis vs explore, held-out prediction accuracy, cost per arm. For masked names the main measure is the famous-drug share.
**Caveat:** masking hides names, not identity: class and targets stay visible (e.g. only one drug is a farnesyltransferase inhibitor), so the masked arm tests name recognition, not whether the model can work out which drug it is.

## 2026-11-27: SHELDON's drug_literature tool shows the reading note (Isaias)
**Decision (Isaias):** `drug_literature` now prepends the reading note, as `pair_literature` already did. The agent sees the note with any paper, so SHELDON now does too.
**Why:** the note's main point (publication volume is not evidence of combining well) matters most for single-drug papers; leaving it out of one tool was an unintended difference between the arms.
**For the report:** SHELDON is a two-seed case study compared on strong finds, picks, cost and strong finds per dollar; it keeps no hypothesis list in the agent's format and makes no held-out predictions, so the process measures and mechanism test are agent-only.

## 2026-11-27: One spend log per API key; finished seeds never rerun; run order (Isaias)
**Decision (Isaias):** both run scripts take `--key 1|2`. Key 1 reads `LLM_API_KEY` and logs to `runs/llm_spend.jsonl` (unchanged); key 2 reads `LLM_API_KEY_2` and logs to `runs/llm_spend_key2.jsonl`. Each key has its own $30 cap, checked before every call (`settings.KEYS`). Both scripts skip a seed whose outputs already exist, unless `--overwrite`; the agent writes its run log last, so a seed that crashed partway counts as unfinished and is rerun. Run order on key 1: smoke run (literature, seed 0), literature 1–4, no literature 0–4, SHELDON short check, masked names 0–2.
**Why:** a second key may be added, and one shared log would mix the two caps. Skipping finished seeds means rerunning a command after a crash or interruption never pays twice. Key 1's planned runs come to about $28.75 of $30 after the v3 changes, so the order puts the two primary comparisons first; a shortfall would cut a masked-names seed.
**For the report:** with adaptive thinking no temperature can be set, so a rerun of a seed will not match exactly; every answer is logged.

## 2026-11-27: Famous drug = at least 1,000 PubMed papers, fixed before any real run (Isaias)
**Decision (Isaias):** a drug is famous if at least 1,000 PubMed papers name it in the title or abstract (dataset ID or generic name, the same name clause the literature searches use; `ccagent/familiarity.py`). Pairs are famous (both), mixed or obscure (neither). Counts fetched today into `data/reference/drug_familiarity.csv` (`scripts/fetch_drug_familiarity.py`, one PubMed count query per drug, no model calls).
**Result:** 26 famous, 12 obscure, the same split as the iteration-1 pilot. The obscure drugs are MK-4541 (2), L778123 (12), MRK-003 (18), MK-5108 (25), MK-8776 (59), MK-8669 (118), BEZ-235 (168), dinaciclib (260), AZD1775 (304), PD325901 (483), ABT-888 (608), MK-2206 (692). Niraparib (MK-4827, 1,019; 1,012 on Nov 13) is the only drug near the line; the next one down is 692.
**Why:** the definition had to be fixed before any results exist; matching the pilot keeps its 63% vs 36% figure comparable. Since 1,000 is a round number rather than a natural gap, the report also uses the raw counts, so no conclusion rests on niraparib's side of the line.

## 2026-11-27: Two $50 keys; primary comparisons on seeds 0–9; caps $48; run in checked batches (Isaias)
**Decision (Isaias):** Isaias and Ryan each provide a key with $50. Each key's hard cap is $48 (`settings.BUDGET_USD`), leaving room for billing rounding and estimates that run high. The two primary comparisons (agent vs BO, agent vs no-literature) now use seeds 0–9 instead of 0–4; masked names goes from 3 seeds to 5. Seeds 5–9 had never been used (tuning used 100–104).
**Plan (estimates):** key 1, about $41: literature 0–4 (seed 0 is the smoke run), no literature 0–4, SHELDON short check on practice seed 100, masked names 0–4, no critique 0–4. Key 2, about $39: literature 5–9, no literature 5–9, SHELDON 0–1. About $80 of the $96 the caps allow.
**Rule:** the seed count is fixed now, before any real result. Runs go in batches with `scripts/spend_report.py` checked after each. If money runs short, seeds are dropped on cost alone, never on results, and the report states how many ran.
**Why:** with 5 seeds only differences of roughly 20–25 strong finds are reliably detectable; with 10, roughly 14–17. More seeds for the primary arms is the best use of the extra money.

## 2026-11-27: Baselines on seeds 5–9
**Result** (offline, sample SD): random 11.0 ± 3.5 [13, 11, 5, 14, 12]; uncertainty 8.2 ± 2.8 [5, 8, 11, 6, 11]; BO 47.4 ± 13.0 [47, 43, 47, 32, 68]; random from shortlist 34.0 ± 4.3 [29, 31, 34, 36, 40]. Over seeds 0–9: random 10.8 ± 3.2, uncertainty 11.8 ± 4.9, BO 47.3 ± 10.5, random from shortlist 39.6 ± 12.0.
**Effect on the report:** on seeds 0–4 random-from-shortlist looked equal to BO (45.2 vs 47.2); over ten seeds BO is about 8 ahead, so the limitation now says most, not all, of BO's gain comes from the shortlist.

## 2026-11-27: Agent model changed to Gemini 4 Argon, thinking level medium (Isaias)
**Decision (Isaias):** every arm and SHELDON now use Gemini 4 Argon (`gemini-4-argon`) at thinking level `medium`, through the Gemini Interactions API (google-genai 3.3.0, the newest release more than two weeks old). This replaces Claude Sonnet 5.5 (Nov 26 entry), because both $50 credits are on the Gemini API. No real run had been made with Sonnet in this repo, so nothing is mixed: all reported runs use one model.
**Why Argon:** of the current Gemini models it is the closest to the earlier setup: a frontier reasoning model ("efficient Gemini 4 frontier reasoning model"), default thinking level medium, and the same list price as Sonnet 5.5 ($2 / $10 per million input / output tokens), so the cost plan still roughly holds. Gemini 3.8 Flash would cost about a third as much but is a previous-generation model, which would make any literature effect harder to see.
**Price change:** Argon's price doubles on 2026-12-01 ($4 / $20). The ledger prices by date (`settings.PRICE_CHANGES`), so a later run is never undercounted, but the plan needs every paid run done by 2026-11-30.
**How it is called** (`ccagent/llm/real.py`): fixed system prompt as the system instruction, step prompt as input, JSON schema as `response_format`, `store=False`. Implicit caching only (automatic above 4,096 prompt tokens). There is no server-side refusal fallback: any status other than `completed` (incomplete, failed, blocked) returns no text, so the step retries and then falls back as before; the status and error are logged and counted.
**Pricing never undercounts:** the documentation does not say whether cached tokens are inside `total_input_tokens` or thought tokens inside `total_output_tokens`, so all input is charged at the full rate and thought tokens are added unless `total_tokens` shows they are already counted. Raw usage is logged per call for exact recomputation. SHELDON uses its OpenAI-compatible backend pointed at Gemini's endpoint, with `reasoning_effort: medium` added (the endpoint maps it to thinking level medium) and the same token rule.
**Checks (offline):** request bodies for all four steps validate against the SDK's own request model with schemas intact; real SDK response objects (completed, incomplete, failed) go through the client correctly; 257 tests pass.
**Consequences:** the iteration-1 pilot used Sonnet 5.5, so it is a different model as well as a different code version; it is context only, as already decided. The Nov 26 model entry and the Nov 27 SHELDON client entry are superseded. Cost estimates per seed carry over from Sonnet's token counts at the same price but are uncertain until the smoke run, since the two models think at different lengths.

## 2026-11-27: Per-seed cost cap; fail fast on a zero quota (first contact with the Gemini API)
**Decision:** `run_agent --max-usd` (default $6, about 2.5x the per-seed estimate) stops a seed once its own logged spend reaches the cap, checked before every call (Isaias asked for runs to stop if they get far too expensive). The client turns off the SDK's internal retries (one attempt, 5-minute timeout) and does its own: rate limits, timeouts and server errors are retried with a pause, but a quota of zero ("limit: 0") is not, and the HTTP status is now read from the SDK's `status_code`.
**Why:** the first smoke-run attempt was refused at once (403, the key was not allowed to call the Gemini API; no charge). With a new key, the first call hung: the project is on the free tier, whose quota for Gemini 4 Argon is zero, and the SDK retried the 429 silently. Both were account settings, not code; nothing was spent. The retry check would also have missed every transient error, since it read the wrong attribute.
**Needed before any run:** paid billing (Tier 1) on the project the key belongs to.

## 2026-11-28: Gemini through Vertex AI, so the Google Cloud education credit pays (Isaias)
**Decision (Isaias):** the agent and SHELDON can call Gemini 4 Argon through Vertex AI in a Google Cloud project instead of the Gemini API with a key. A key slot uses Vertex when `LLM_VERTEX_PROJECT` (slot 2: `LLM_VERTEX_PROJECT_2`) is set, signed in with the machine's Google application-default login; otherwise it uses the API key as before. Same model ID, same request (Interactions API; the SDK routes it to `aiplatform.googleapis.com/v1beta1/projects/<project>/locations/global`), same caps and spend logs; the endpoint is logged with every call. SHELDON uses Vertex's OpenAI-compatible endpoint (`.../locations/global/endpoints/openapi`, model `google/gemini-4-argon`, `reasoning_effort: medium`), refreshing the hour-long access token before calls.
**Why:** AI Studio reported the "Billing Account for Education" ($50 GCP credit) as "inactive or unsupported" for the Gemini API, and its Set up billing button attached projects to a standard paid setup instead. Google Cloud credits normally apply to Vertex AI. Argon has Vertex SKUs on the global endpoint.
**Before any run:** link the project to the education billing account, enable the Vertex AI API, and confirm Argon's Vertex price from the billing catalog (the code keeps the Gemini API list price until then).

## 2026-11-28: Agent model changed to Gemini 4 Hydrogen on Vertex AI (Isaias)
**Decision (Isaias):** every arm and SHELDON use Gemini 4 Hydrogen (`gemini-4-hydrogen`) at thinking level `medium`, through Vertex AI in project `cs224-487714`, which is now billed to "Billing Account for Education" (the $50 GCP credit) with the Vertex AI API enabled. This replaces Gemini 4 Argon (Nov 27). No real agent run had been made with Argon or Sonnet, so all reported runs use one model.
**Why:** Google's Cloud Billing catalog lists Argon on Vertex at $4 / $20 per million input / output tokens (twice its Gemini API price), which on one $50 credit would fit only the two primary arms at five seeds. Hydrogen is $1.50 / $7.50 on Vertex, so every arm fits (both primary arms, masked names and no critique at five seeds, two SHELDON seeds; about $43.50), with seeds 5–9 of the primary arms on a second credit if one works. No price change is listed, so the Nov 30 deadline no longer applies.
**Capability:** on Artificial Analysis (one source, not to be quoted precisely in the report), Hydrogen at medium scores 41 on its Intelligence Index against 48 for Argon at medium and 31 for Sonnet 5.5 at medium; it ties or beats Argon on knowledge, expert science and document reasoning, and trails it on long multi-step tool use (Terminal-Bench 28% vs 56%), where it is level with Sonnet 5.5. So it is at least comparable to the originally chosen model. SHELDON, which works through long tool chains, is where the gap to Argon would matter most; the report says so.
**Cost estimates:** Hydrogen's cost per task there is close to Sonnet 5.5's, so the Sonnet-based per-seed estimates are scaled by its price ratio (0.75): about $1.75 per literature seed, $1.37 without literature.
**Check:** one call through Vertex (2.4 s, status completed, valid JSON, $0.0013, logged as run `vertex_check_practice`); Vertex reports thought tokens apart from output (total_tokens = input + output + thought), so the ledger charges them once.

## 2026-11-28: First real smoke-run attempt (Hydrogen, Vertex): stopped by capacity, cost measured
**What happened:** the literature arm, seed 0, made 3 calls (all completed, valid answers), then Vertex answered the 4th with 429 "Resource exhausted" and the client gave up after 4 tries over about 35 s; the seed is unfinished and will rerun from the start. Spent $0.18.
**Measured per call:** about 8,000–9,700 input tokens and 3,800–7,700 thought tokens, $0.047–0.081 per call; thinking is most of the cost. That projects to about $4.40 per literature seed, about 2.5x the price-scaled estimate ($1.75).
**Fix:** retries for capacity errors now go up to 8 tries with waits doubling from 10 s to at most 2 min.
**Open:** at this cost one $50 credit fits only the two primary arms at five seeds; the thinking level and plan are to be decided.

## 2026-11-28: Run plan with SHELDON required; Flex tier with standard fallback (Isaias)
**Decision (Isaias):** SHELDON is required, never optional: it runs right after the two primary arms and before the ablations; a shortfall cuts ablation seeds. Primary arms and SHELDON run on Vertex's standard tier. `run_agent --tier flex` sends each call on Vertex's Flex tier (same model and request, half price, $0.75 / $3.75 for Hydrogen) and, if Flex answers 429 / 503 or not within 3 minutes, sends the same call on standard; each call is priced and logged by the tier that served it. Flex is for the masked-names arm if money requires.
**Order on Isaias's credit:** smoke run (literature, seed 0), then literature seeds 1–3 and no literature 0–3 (4 seeds each first, so SHELDON still fits without a second credit), then SHELDON (a practice-seed check, then real seeds). Fifth seeds, no critique and masked names go on Ryan's credit if he has the course credit, or on what is left.
**Comparability:** Flex and standard serve the same model; the risk is unequal failure rates (more fallbacks to BO's batch in one arm), so the report gives retry and fallback rates per arm and states which arm used Flex.

## 2026-11-28: Flex is not available for Gemini 4 on Vertex; plan A (Isaias)
**Finding:** a real Flex request for Hydrogen was served on standard (the response reports `service_tier: standard`; priced correctly at standard, $0.0014). Google's Vertex Flex PayGo page lists only Gemini 3.8 Flash and older and says Flex is not supported for Gemini 4 models; the Hydrogen Flex SKUs in the billing catalog are apparently listed ahead of availability. The Flex code stays but is unused.
**Smoke run:** a second attempt on standard ran 5 rounds (15 calls, all valid, about 45 s each) and was stopped by hand at $1.02 because the cost per round was rising ($0.16, 0.22, 0.20, 0.20, 0.24), pointing to about $6–7 per literature seed, enough to hit the $6 per-seed cap near the end and lose the seed. Total spent so far $1.20.
**Decision (Isaias), plan A:** Hydrogen on standard, per-seed cap $9. Isaias's credit: literature and no literature, seeds 0–2, run two at a time. Ryan's credit (if he has the course credit): SHELDON, 2 seeds (required), then a fourth seed per primary arm. Masked names and no critique only with what is left. Seeds are dropped for cost only; the report states how many ran.

## 2026-11-28: Primary arms, seeds 0–2 (Gemini 4 Hydrogen, Vertex standard)
**Result** (strong finds, primary definition; sample SD): with literature 55.3 ± 12.9 [70, 46, 50]; without literature 52.7 ± 23.2 [74, 56, 28]. Same seeds: BO 41.3 [40, 41, 43], random from shortlist 48.3 [62, 25, 58]. Paired differences: with − without literature −4, −10, +22; with literature − BO +30, +5, +7; without literature − BO +34, +15, −15.
**Process:** 438 model calls, every answer valid (one retry in all), no select fallbacks to BO's batch, so every pick is the agent's own. Hypotheses: 426 with literature (157 mechanistic), 429 without (233 mechanistic). Famous-drug share of hypothesis drug mentions over three seeds: 58% with literature vs 55% without (seed 0 alone: 52% vs 37%; pilot: 63% vs 36%). Held-out predictions: 133 and 213.
**Cost:** $5.02, $5.22, $5.08 per literature seed; $4.69, $4.74, $4.61 without literature; $29.36 for the six seeds; key 1 total about $30.5 of $48. One pause of about 8 minutes on literature seed 2 (a Vertex capacity spell) was absorbed by the retries.
**Not yet:** these are three of the planned seeds; no conclusion is drawn from them. Fourth seeds and SHELDON depend on Ryan's credit or what is left on key 1.

## 2026-11-29: SHELDON seed 0 (Gemini 4 Hydrogen, Vertex standard)
**Result:** 74 strong in all 250 experiments (same seed: agent with literature 70, without literature 74, BO 40, random from shortlist 62). 273 model calls, 0 errors; 27 of 63 run_experiments batches accepted (the rest refused by the tool, mostly a stale shortlist or a repeated experiment; refusals cost no experiments). 58 minutes.
**Cost:** SHELDON's own estimate $10.05; our ledger $15.13. The gap is caching: 3.77M of SHELDON's input tokens were served from Vertex's implicit cache, which our ledger charges at the full input rate by design (never undercount) and SHELDON at the cache rate. The real bill is probably near SHELDON's figure; Cloud Billing reports (which lag by hours) will settle it. Practice check before it (seed 100, 3 rounds, separate folder): ledger $2.48, SHELDON estimate $1.79.
**Budget:** key 1's ledger now reads $48.17, past its $48 cap, so no further run can start on key 1; by the cache-adjusted figures about $42.40 of the $50 credit is spent. SHELDON seed 1 and the fourth primary seeds wait for Ryan's credit.

## 2026-11-29: SHELDON gets the agent's held-out prediction step (Isaias)
**Decision (Isaias):** SHELDON is now scored on the held-out mechanism test too, not on discovery only, because the research question has both halves and SHELDON is the main outside comparison. The step runs after SHELDON's run is over, as the agent's does, so its 250 picks and its 74 are unchanged (`ccagent/sheldon_heldout.py`, `scripts/sheldon_heldout.py`). (1) SHELDON's own final hypothesis list (`sheldon.final` in its trace); the ones it shelved are left out and listed with its reason (seed 0: h12, h20, h21, h22 standing; 18 shelved). (2) One call restates each standing hypothesis in the agent's format, one item per drug pair it predicts will score high, with its responders and responder feature (`RESTATE_SHELDON`); code refuses any drug or cell line the source text does not name, so the restatement cannot add claims. (3) The items get the agent's status rule on SHELDON's 250 results. (4) The agent's held-out step unchanged: same system prompt, prompt, checks, retry, model and thinking level. Both arms are then scored by the same function.
**Why:** this is the closest match possible: the only difference from the agent is step 2, needed because SHELDON writes multi-pair free-text hypotheses. The report states that step and the restated items are saved for review.
**Result, seed 0** (Nov 29, key 1, at Isaias's go-ahead past the ledger's $48 cap via a one-off `--budget-usd 49.5` on this script only; the default cap is unchanged): 3 calls, $0.17. The restatement needed one retry: its first answer gave 10 and 8 items for h21 and h22, over the 6-per-hypothesis limit. It gave 19 items from the 4 standing hypotheses. 10 of them carry a responder feature and a non-empty held-out prediction; the other 9 have no feature in SHELDON's text, and the model correctly predicted no held-out responders for them. Four drug pairs appear twice because two SHELDON hypotheses both claim them, so the scoring has to handle repeated pairs the same way for both arms.

## 2026-11-29: Held-out predictions scored (offline)
**Method** (`ccagent/heldout_eval.py`, `scripts/score_heldout.py`): every drug pair was run in all 10 held-out lines, so each prediction is tested within its own pairs. An experiment's value is the smaller of its synergy and inhibition percentiles, both ranked within its held-out line. The gap is the mean value in the predicted lines minus the mean in the other held-out lines, over the pairs the hypothesis covers (in percentile points, so 0.04 = 4 points). Null: the same number of lines picked at random for each prediction, 10,000 draws; one-sided p. Predictions naming no line are counted as "no fit" and not tested.
**Result** (mean gap; share of predictions pointing the right way; p):

| Arm | Seed 0 | Seed 1 | Seed 2 | Pooled |
|---|---|---|---|---|
| With literature | −0.011 (n=33) | +0.047 (n=46) | +0.010 (n=27) | +0.020, 53% right, p=0.08 (n=106) |
| Without literature | +0.004 (n=46) | +0.071 (n=71) | +0.026 (n=52) | +0.039, 57% right, p=0.0002 (n=169) |
| SHELDON | +0.097 (n=10) | – | – | 70% right, p=0.048 |

Deduplicating repeated predictions changes little (with literature pooled +0.024, p=0.048; SHELDON +0.097, p=0.052, n=9).
**Reading:** the predictions point the right way slightly more often than chance, by a few percentile points. Seed-to-seed variation is as large as the effect: seed 1 drives most of the agent's signal. SHELDON's seed-0 gap is the largest, but it rests on 10 predictions from one seed. **Caveats for the report:** predictions within a run share drugs and are not independent, so pooled p-values are optimistic; these are secondary analyses with several comparisons; and SHELDON's predictions went through the restatement step.

## 2026-12-01: SHELDON seeds 1 and 2 (Gemini 4 Hydrogen, Vertex standard, key 1 past its cap) (Isaias)
**First attempt (Ryan's project `cs224n-487913`, key 2):** both seeds stopped after 10 experiments: every call returned 429 "resource exhausted", including single tiny calls over the next 5 minutes, although billing was linked. Probably a low quota on the new project. $0.27 spent (key 2 log). The two partial runs are kept apart in `runs/sheldon/failed_ratelimit_2026-12-01/` and are not results.
**Decision (Isaias):** run both seeds on Isaias's project (`cs224-487714`, the route seed 0 used), paid past the course credit; that project is now billed to "My Billing Account". `scripts/run_sheldon.py` gained a one-off `--budget-usd` (used here at 87; the default cap is unchanged). Same command as seed 0 (`--max-usd 12`), one seed at a time; the saved configs differ from seed 0's only in the seed. SHELDON's call cache replayed the failed attempts' first calls (identical requests, same model), so those answers were not re-bought.
**Result:** seed 1: 54 strong (268 calls, 0 errors, 60 min; 27 of 64 run_experiments accepted; 16 of the 54 from AZD1775 + MK-8776). Seed 2: 52 strong (291 calls, 0 errors, 66 min). SHELDON over seeds 0-2: 60.0 [74, 54, 52]; same seeds: agent with literature 55.3, without 52.7, BO 41.3, random from shortlist 48.3. SHELDON beat BO on every seed; the gaps among the three LLM methods are within seed-to-seed spread.
**Cost:** SHELDON's own estimates $9.65 and $10.28 (cache-discounted); our ledger $14.51 and $15.77 (cached input at full rate by design).
**Held-out step:** seed 1: 3 standing hypotheses (26 shelved), 13 restated items, 3 calls (one retry), $0.16; seed 2: 6 standing (21 shelved), 14 items, 2 calls, $0.12.

## 2026-12-02: Held-out scores with three SHELDON seeds (offline)
**Result** (`runs/analysis/heldout_scores.csv`; gap in percentile points, one-sided p against random lines): SHELDON per seed +0.097 (n=10, p=0.048), +0.177 (n=10, p=0.0006), +0.039 (n=8, p=0.26); pooled +0.109, 75% positive, p=0.0004 (n=28; deduplicated +0.109, p=0.0003, n=27). Agent arms unchanged: with literature +0.020 (p=0.076, n=106), without +0.039 (p=0.0002, n=169).
**Caveats:** SHELDON's predictions are few (it keeps only 3-6 standing hypotheses per run) and pass through the restatement step; predictions within a run are not independent; several comparisons.
