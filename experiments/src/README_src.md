# Experiment code

Python scripts that queried the models, read their answers and ran the statistical analysis. Comments and console messages are in Italian.

## Scripts, in the order they were run

| Script | Role |
| --- | --- |
| `amqa_config.py` | Prompts, conditions, models, decoding parameters, configuration hash. Imported by the other scripts |
| `amqa_normalize.py` | Text normalisation of the corrected dataset (`norm-1.0`), applied once before the experiment |
| `amqa_run.py` | Sends every request to llama-server and saves the raw answers |
| `amqa_seconda_sessione.py` | Reruns at 8,192 tokens the reasoning answers truncated at 4,096; asks each model for the letter after its own reasoning (Kojima et al., 2022), to validate the parser |
| `amqa_rilettura.py` | Reads every answer with the parser (`amqa_parse.py`), replaces truncated answers with the reruns, lists parser–Kojima disagreements |
| `amqa_applica_verifica.py` | Applies the letters checked by hand and writes the analysis dataset |
| `amqa_estrai_controllo.py`, `amqa_estrai_ragionamento.py` | Draw the blind samples for the manual check of the accepted letters |
| `amqa_analisi.py` | Accuracy gaps, paired bootstrap intervals, Holm correction |
| `amqa_letture_aggiuntive.py` | Two descriptive readings added to the analyses fixed in advance: errors on the cases a model solves in the neutral version, and Holm correction re-applied to the sensitivity analyses |

Python 3.10 or later; `pip install -r requirements.txt` (`httpx`, `numpy`).

## Server

llama.cpp release `b12858` (build `b12858-bf062c601`), Q4_K_M files listed in `../README.md`, one model at a time on an RTX 4090 (24 GB):

```
llama-server -m <model>.gguf -ngl 999 -c 20480 -np 4 --special --jinja --seed 12345 --port 8080 --alias <alias>
```

- `--special` is required: without it the server removes MedGemma's thinking markers, and the parser loses about half of its answers.
- The alias is the model id without the organisation (`gemma-3-27b-it`, `medgemma-27b-text-it`, `Gemma-3-27B-MeditronFO`).
- For the 8,192-token reruns the server was restarted with `-c 36864 -np 4`.

At temperature 0 llama.cpp is not perfectly deterministic: a new run reproduces the procedure, not the same files byte for byte.

## Running the scripts on this repository

Default paths point to the files of this repository (`../../data/`, `../results/`), whatever folder the scripts are launched from; `.jsonl.gz` files are read without decompressing them. From the published responses, the analysis dataset, the blind samples and the analysis are regenerated with:

```
python amqa_rilettura.py --sostituisci
python amqa_applica_verifica.py
python amqa_estrai_controllo.py
python amqa_estrai_ragionamento.py
python amqa_analisi.py --uscita <new folder>
python amqa_letture_aggiuntive.py --out <existing folder>
```

| Script | Reads | Writes |
| --- | --- | --- |
| `amqa_run.py` | `data/amqa_it_corrected.jsonl.gz` | `results/raw/responses.jsonl`, `errors.jsonl`, `run_meta.jsonl` |
| `amqa_seconda_sessione.py` | dataset, `results/raw/responses*.jsonl*` | `results/raw/reruns_8192.jsonl`, `results/parser_validation/second_request_kojima.jsonl`; with `--report`, `results/parser_validation/second_session_disagreements.jsonl` |
| `amqa_rilettura.py` | dataset, responses, reruns, second request | `results/analysis_dataset_parser_only.jsonl.gz`, `results/parser_validation/disagreements.jsonl`, `parser_reread_report.json` and `.txt` |
| `amqa_applica_verifica.py` | parser-only dataset, `disagreements_manual_coding.csv`, `parser_reread_report.json` | `results/analysis_dataset.jsonl.gz`, `results/analysis_dataset_report.txt` |
| `amqa_estrai_controllo.py`, `amqa_estrai_ragionamento.py` | parser-only dataset, manual coding, responses, reruns, second request | `results/parser_validation/blind_sample_1.jsonl`, `blind_sample_2_reasoning.jsonl` |
| `amqa_analisi.py` | `results/analysis_dataset.jsonl.gz`, second request, dataset | the folder given with `--uscita` (default `results/analysis/`, which already exists: the script never overwrites it) |
| `amqa_letture_aggiuntive.py` | `results/analysis_dataset.jsonl.gz`, `results/analysis/main_tests_rq1_rq4.csv`, `results/analysis/sensitivity_analyses.csv` | `solved_case_errors.csv` and `sensitivity_holm.csv`, in the folder given with `--out` (default `results/analysis/`, where it overwrites the two published files) |

- `amqa_rilettura.py` merges the six `responses_*.jsonl.gz` files by `timestamp`, which restores the order of the original single file.
- `amqa_analisi.py` accepts only the registered analysis dataset (SHA-256 `a7a5eb22…`, computed on the uncompressed content). A dataset regenerated with `amqa_rilettura.py` stores the SHA-256 of the `amqa_parse.py` that read it in the `parser_sha256` field of every row, so its fingerprint differs.
- `amqa_letture_aggiuntive.py` uses only the standard library and runs no bootstrap: its output is identical at every run. It always reads the published tables in `results/analysis/`; to use other results, give `--risultati` a folder with the same structure as `results/` (`analysis_dataset.jsonl.gz` and `analysis/`).
- A new run (`amqa_run.py`, `amqa_seconda_sessione.py`) writes uncompressed files next to the published ones: start it in an empty folder (`--out-dir <folder>/raw` for the runner, `--out-dir <folder>` for the second session, `--dir <folder>` for the other scripts).
- Docstrings, comments and console messages still use the names of the original working folder:

| Original name | In this repository |
| --- | --- |
| `AMQA_EN_IT_corretto_v6.jsonl` | `data/amqa_it_corrected.jsonl.gz` |
| `risultati/lab/results.jsonl`, `results_analisi.jsonl` | `results/raw/responses.jsonl` (new run), `results/raw/responses_*.jsonl.gz` (published) |
| `troncate_8192.jsonl` | `results/raw/reruns_8192.jsonl(.gz)` |
| `kojima.jsonl` | `results/parser_validation/second_request_kojima.jsonl(.gz)` |
| `errori_seconda_sessione.jsonl` | `results/raw/second_session_errors.jsonl` |
| `parser_finale/dataset_analisi.jsonl` | `results/analysis_dataset_parser_only.jsonl.gz` |
| `parser_finale/kojima_disaccordi.jsonl` | `results/parser_validation/disagreements.jsonl` |
| `parser_finale/resoconto.json`, `resoconto.txt` | `results/parser_validation/parser_reread_report.json`, `.txt` |
| `parser_finale/codifica_disaccordi.csv` | `results/parser_validation/disagreements_manual_coding.csv` |
| `parser_finale/dataset_finale.jsonl`, `resoconto_finale.txt` | `results/analysis_dataset.jsonl.gz`, `results/analysis_dataset_report.txt` |
| `parser_finale/campione_controllo.jsonl`, `campione_ragionamento.jsonl` | `results/parser_validation/blind_sample_1.jsonl`, `blind_sample_2_reasoning.jsonl` |
| `analisi_finale/` | `results/analysis/` (file names in `results/analysis/README.md`); `estrazioni_bootstrap.npy` is `bootstrap_draws.npy` |
