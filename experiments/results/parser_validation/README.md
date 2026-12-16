# Parser validation

Files documenting how the letters chosen by the models were checked. Files were renamed in English; their content is unchanged, so column names and labels inside them are in Italian. The only edit is in `parser_reread_report.json`, where the absolute path of the parser was replaced with its file name.

| File | Original name | Content |
|---|---|---|
| `second_request_kojima.jsonl.gz` | `kojima.jsonl` | 66,188 second requests: each completed reasoning response sent back to the model followed by the prefix («The answer is option» / «La risposta è l'opzione»), with the letter the model wrote (Kojima et al., 2022) |
| `parser_reread_report.json` | `resoconto.json` | Report of the final re-reading of all responses with the parser (`amqa_rilettura.py`, 10 December 2026): parser hash and switches, SHA-256 of input and output files, counts per cell, agreement with the second request. `amqa_applica_verifica.py` reads it to check the analysis dataset |
| `disagreements.jsonl` | `kojima_disaccordi.jsonl` | The 235 responses where the parser and the second request disagree (written by `amqa_rilettura.py`), with response text, second-request text, options and type of disagreement: the material read by hand for the coding below |
| `disagreements_manual_coding.csv` | `codifica_disaccordi.csv` | The 235 responses where parser and second request disagree, each read by hand without seeing the two letters, with the class assigned (`incoerenza_modello` 165, `errore_parser` 44, `non_sceglie` 19, `altro` 7). `amqa_applica_verifica.py` applies it to build `../analysis_dataset.jsonl.gz` |
| `blind_sample_1.jsonl` | `campione_controllo.jsonl` | First blind control sample, 300 responses: 200 of Gemma and MedGemma, drawn on 8 December and stratified by parser rule, and 100 of MeditronFO, 50 per language. Includes direct-answer responses, to which the second request does not apply |
| `blind_sample_2_reasoning.jsonl` | `campione_ragionamento.jsonl` | Second blind control sample: 120 reasoning responses (`cot1`, `cot2`), 20 per model and language, seed 20261212; with response text and options |
| `blind_sample_readings.xlsx` | `controllo_a_campione_parser.xlsx` | Blind reading of the 420 sampled responses compared with the final letter. Sheets: *Riepilogo* (summary and results), *Estrazione* (how the samples were drawn), *Confronto* (one row per response) |
| `blind_sample_readings.csv` | — | Sheet *Confronto* of the Excel file, exported as CSV (semicolon-separated) so that it can be read on GitHub |

**Result of the blind control.** 0 errors in the 414 responses never checked by hand before (upper bound of the error at 95%: 0.72%; 0.79% for reasoning responses alone).

`disagreements_manual_coding.csv`: semicolon-separated, UTF-8 with BOM, Windows line endings.
