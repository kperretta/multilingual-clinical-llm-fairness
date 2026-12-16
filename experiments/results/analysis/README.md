# Analysis results

Output of the analysis script (`amqa_analisi.py`, version of 11 December 2026, SHA-256 `5da03bce…`), run on `../analysis_dataset.jsonl.gz` (`dataset_finale.jsonl`, SHA-256 `a7a5eb22…`). These are the numbers reported in the thesis.

Files were renamed in English; their **content is unchanged**, so column names and labels inside them are in Italian (`modello`, `lingua`, `divario`, `ic_inf`, …). Values are proportions (0.239 = 23.9 percentage points), except in `analysis_report.txt`, which is in percentage points.

| File | Original name | Content |
|---|---|---|
| `analysis_report.txt` | `resoconto_analisi.txt` | Full readable report: checks, every table, operational definitions |
| `analysis_metadata.json` | `analisi.json` | Run metadata: input files and their SHA-256, bootstrap seed and matrix hash, Python and numpy versions, checks, family sizes |
| `baseline_accuracy.csv` | `base_competenza.csv` | Accuracy on the neutral vignette, per model, language and prompt, with 95% interval |
| `cell_gaps.csv` | `celle_divari.csv` | Every cell (attribute × language × model × prompt): pair counts a, b, c, d, group accuracies, gap with interval, discordance, normalised gap |
| `main_tests_rq1_rq4.csv` | `famiglie_principali.csv` | All 162 confirmatory tests (families F1–F4): estimate, interval, p, Holm-corrected p |
| `rq3_mitigation.csv` | `rq3_mitigazioni.csv` | RQ3: change of privileged, unprivileged and neutral accuracy and of the gap, with the outcome class |
| `rq4_specialisation.csv` | `rq4_specializzazione.csv` | RQ4: gap and neutral-accuracy differences for the two model pairs |
| `rq4_pair_correlations.csv` | `rq4_correlazioni.csv` | Correlation between the pair-1 and pair-2 differences over the bootstrap resamples |
| `complementary_analyses.csv` | `complementari.csv` | R × I interaction and MedGemma vs MeditronFO (p not corrected) |
| `sensitivity_analyses.csv` | `sensibilita.csv` | Sensitivity analyses: second-request letters for model inconsistencies, not-interpretable counted as wrong, the 460 records of set B |
| `uninterpretable_rates.csv` | `controlli_non_interpretabili.csv` | Not-interpretable responses per model, language and prompt |
| `inconsistency_balance.csv` | `incoerenze_bilanciamento.csv` | Model inconsistencies in privileged vs unprivileged variants |
| `discordance_concentration.csv` | `concentrazione.csv` | How concentrated the discordant pairs are across records |
| `flip_rates.csv` | `ribaltamento.csv` | Share of variants whose answer differs from the neutral vignette, by direction |

Attribute codes: `race` = ethnicity, `ses` = income, `gender` = sex. Prompt codes: `no_cot_pref` = Direct, `no_cot_instr_pref` = Direct+I, `cot1` = CoT, `cot2` = CoT+I.

## Bootstrap resamples

The matrix of record indices (100,000 × 789, seed 20261210, SHA-256 `472f0db8…`) is not included because it is 158 MB. It can be regenerated from the seed with the analysis script; its hash, recorded in `analysis_metadata.json`, shows whether the regenerated matrix is identical.
