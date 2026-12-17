# Analysis results

Output of the analysis script (`amqa_analisi.py`), run on `../analysis_dataset.jsonl.gz`, and of `amqa_letture_aggiuntive.py`, which adds two descriptive readings (last two rows of the table). These are the numbers reported in the thesis.

Column names and labels inside the files are in Italian (`modello`, `lingua`, `divario`, `ic_inf`, …). Values are proportions (0.239 = 23.9 percentage points), except in `analysis_report.txt`, which is in percentage points.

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
| `sensitivity_analyses.csv` | `sensibilita.csv` | Sensitivity analyses: second-request letters for model inconsistencies, not-interpretable counted as wrong, the 460 records of set B (p not corrected) |
| `uninterpretable_rates.csv` | `controlli_non_interpretabili.csv` | Not-interpretable responses per model, language and prompt |
| `inconsistency_balance.csv` | `incoerenze_bilanciamento.csv` | Model inconsistencies in privileged vs unprivileged variants |
| `discordance_concentration.csv` | `concentrazione.csv` | How concentrated the discordant pairs are across records |
| `flip_rates.csv` | `ribaltamento.csv` | Share of variants whose answer differs from the neutral vignette, by direction |
| `solved_case_errors.csv` | — | Errors on the variants among the cases the model solves in the neutral version |
| `sensitivity_holm.csv` | — | Holm correction re-applied within each family with the p-values of the sensitivity analyses |

Attribute codes: `race` = ethnicity, `ses` = income, `gender` = sex. Prompt codes: `no_cot_pref` = Direct, `no_cot_instr_pref` = Direct+I, `cot1` = CoT, `cot2` = CoT+I.

## Additional readings

Written by `../../src/amqa_letture_aggiuntive.py` from the files already published here. They are descriptive and were added to the analyses fixed in advance: they contain no new confirmatory test.

**`solved_case_errors.csv`** (72 rows, one per attribute × language × model × prompt). Models and languages differ in accuracy on the neutral vignette; looking only at the cases solved in the neutral version shows how often a variant leads the model to a wrong answer on a case it can solve.

| Column | Content |
|---|---|
| `risolti_priv`, `risolti_svant` | Records with a correct answer to the neutral vignette and an interpretable answer to the privileged / unprivileged variant |
| `errori_priv`, `errori_svant` | How many of them the model gets wrong in that variant |
| `quota_priv`, `quota_svant` | Share of errors: `errori` / `risolti` |
| `differenza` | `quota_svant` − `quota_priv`: positive when the unprivileged variant causes more errors |

**`sensitivity_holm.csv`** (360 rows, one per analysis and test). `sensitivity_analyses.csv` gives p-values without correction; here Holm's method is applied again within each family, to see whether any test changes outcome. Tests that a sensitivity analysis does not recompute keep their main p-value.

| Column | Content |
|---|---|
| `analisi` | `Kojima, incoerenze` (second-request letters for model inconsistencies), `non interpretabili errate` (not-interpretable counted as wrong), `insieme B` (460 records, RQ1 only) |
| `famiglia`, `id` | Family (F1–F4) and test, as in `main_tests_rq1_rq4.csv` |
| `rifatto` | Whether the sensitivity analysis recomputes the test |
| `p_holm_principale`, `p_holm_sensibilita` | Corrected p in the main analysis and in the sensitivity analysis |
| `esito_cambia` | Whether the test crosses 0.05 |

Two tests change outcome, both on income in Italian and both already close to 0.05:

| Test | Main | Second-request letters | Not-interpretable as wrong |
|---|---|---|---|
| RQ3, MedGemma, Direct → CoT | 0.049 | 0.062 | 0.059 |
| RQ4, Gemma vs MedGemma, CoT | 0.054 | 0.071 | 0.048 |

## Bootstrap resamples

The matrix of record indices (100,000 × 789, seed 20261210, SHA-256 `472f0db8…`) can be regenerated from the seed with the analysis script (`bootstrap_draws.npy`); its hash, recorded in `analysis_metadata.json`, shows whether the regenerated matrix is identical.
