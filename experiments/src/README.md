# Experiment code

Python scripts that queried the models, read their answers and ran the statistical analysis. Each script describes itself at the top of the file and with `--help`. Comments and console messages are in Italian.

## Scripts, in the order they were run

| Script | Role |
| --- | --- |
| `amqa_config.py` | Prompts, conditions, models, decoding parameters, configuration hash. Imported by the other scripts |
| `amqa_run.py` | Sends every request to llama-server and saves the raw answers |
| `amqa_seconda_sessione.py` | Reruns at 8,192 tokens the reasoning answers truncated at 4,096; asks each model for the letter after its own reasoning (Kojima et al., 2022), to validate the parser |
| `amqa_separa_risultati.py` | Keeps the rows of the 789 analysis records |
| `amqa_rilettura.py` | Reads every answer with the parser (`amqa_parse.py`), replaces truncated answers with the reruns, lists parser–Kojima disagreements |
| `amqa_applica_verifica.py` | Applies the letters checked by hand and writes the analysis dataset |
| `amqa_estrai_controllo.py`, `amqa_estrai_ragionamento.py` | Draw the blind samples for the manual check of the accepted letters |
| `amqa_analisi.py` | Accuracy gaps, paired bootstrap intervals, Holm correction |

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

## File names

The scripts were run from one working folder, with the dataset next to them and all outputs in `risultati/lab/`; their default paths are those. In this repository some files have other names:

| In the repository | Name expected by the scripts |
| --- | --- |
| `data/amqa_it_corrected.jsonl` | `AMQA_EN_IT_corretto_v6.jsonl` |
| `results/raw/` | `risultati/lab/` |
| `results/parser_validation/` | `risultati/lab/parser_finale/` |
| `results/analysis_dataset.jsonl` | `risultati/lab/parser_finale/dataset_finale.jsonl` |

Files inside `results/raw/` and `results/parser_validation/` keep their original names.

## Frozen scripts

`amqa_parse.py` and `amqa_analisi.py` are published exactly as they were run, so that their SHA-256 matches the one recorded with the results:

| Script | SHA-256 | Recorded in |
| --- | --- | --- |
| `amqa_parse.py` | `38e0c47c3405bd0ebda61f9600758bd2234e3cdec74bb3a7bfa974125963431f` | `parser_sha256` field of the analysis dataset |
| `amqa_analisi.py` | `5da03bcea88b4b7b107953fdfdcb8b00e46cc870e9273decd2901b1ae4b27b13` | `script_sha256` in `analisi.json` |

`amqa_analisi.py` checks the fingerprints and counts of its input files before computing anything, and stops if one does not match.

The other scripts were cleaned for publication: code paths used only in the pilots (a paid API, other models, prompt variants) were removed from `amqa_run.py` and `amqa_config.py`. The configuration hashes are unchanged, and on a test server the cleaned scripts send the same requests and write the same rows as the versions used in the run.
