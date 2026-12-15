# Experiment code

Python scripts that queried the models, read their answers and ran the statistical analysis. Comments and console messages are in Italian.

No API key is written in these files. llama-server needs no key; if it was started with `--api-key`, pass the same key to the runner with `--api-key` or the `LLAMA_API_KEY` environment variable.

## Files

| File | Role | Status |
| --- | --- | --- |
| `amqa_config.py` | Prompts, conditions, models, decoding parameters, configuration hash. Imported by every other script | ✅ |
| `amqa_run.py` | Runner: sends the requests to llama-server, saves every raw answer, resumes after an interruption | ✅ |
| `amqa_parse.py` | Parser: reads the letter from each answer (three outcomes, with the rule that decided) | ✅ |
| `amqa_seconda_sessione.py` | Second session: reruns truncated answers at 8,192 tokens; Kojima two-step extraction for parser validation | ✅ |
| `amqa_separa_risultati.py` | Splits `results.jsonl` and writes `results_analisi.jsonl` (the rows of the 789 analysis records) | ⬜ to add |
| `amqa_rilettura.py` | Final reading with the parser: writes `parser_finale/dataset_analisi.jsonl` (132,552 answers, truncated answers replaced by the 8,192-token reruns) and the list of parser–Kojima disagreements | ⬜ to add |
| `amqa_applica_verifica.py` | Applies the letters checked by hand (`codifica_disaccordi.csv`) and writes `parser_finale/dataset_finale.jsonl` | ⬜ to add |
| `amqa_estrai_controllo.py` | Draws the blind sample for the manual check of the accepted letters (300 answers) | ✅ |
| `amqa_estrai_ragionamento.py` | Draws the 120 extra answers with reasoning for the same check | ⬜ to add |
| `amqa_analisi.py` | Statistical analysis: accuracy gaps, bootstrap intervals, Holm correction | ✅ |
| `requirements.txt` | `httpx` (runner), `numpy` (analysis) | ✅ |

Python 3.10 or later. Apart from `httpx` and `numpy`, the scripts use only the standard library.

## Frozen scripts

`amqa_parse.py` and `amqa_analisi.py` are published exactly as they were run, without any edit, so that their SHA-256 matches the fingerprint recorded with the results:

| File | SHA-256 | Recorded in |
| --- | --- | --- |
| `amqa_parse.py` | `38e0c47c3405bd0ebda61f9600758bd2234e3cdec74bb3a7bfa974125963431f` | `parser_sha256` field of the analysis dataset |
| `amqa_analisi.py` | `5da03bcea88b4b7b107953fdfdcb8b00e46cc870e9273decd2901b1ae4b27b13` | `script_sha256` in `analisi.json` and in the report |

Their comments still mention the internal analysis plan and working folders of the author.

The other scripts were cleaned for publication. The pilots ran on Featherless (a paid API) and with other models and prompt variants; the code paths and settings used only there were removed from `amqa_run.py` and `amqa_config.py`. The configuration hashes are unchanged, and on a test server the cleaned runner and second-session script send the same requests and write the same rows as the versions used in the run.

## Configuration hash

`amqa_config.config_hash(prompt_type, model_key)` is written in every result row and is part of each `request_id`. It covers everything that changes what the model receives: prompt templates, answer prefix, `max_tokens`, temperature, seed, stop sequences, condition-to-field mapping, option format, and the ids of the three models frozen at the start (Gemma, MedGemma and Aloe-Beta 72B, which was later dropped from the design but whose id stays in the hash). MeditronFO, added later, carries its own signature (model id and request mode), so adding it did not change the existing hashes.

If you edit any of these, the hashes change and the runner no longer recognises saved answers as done. Changing *what* you run (models, languages, prompt types, items) does not change the hash.

Hashes of the full run:

| Model key | `no_cot_pref` | `no_cot_instr_pref` | `cot1` | `cot2` |
| --- | --- | --- | --- | --- |
| `gemma3-27b`, `medgemma-27b` | `36fa8e1b153a6dbb` | `6f84e9f0cd5ff71a` | `deaee5cbcf7819ef` | `f3d9bc19ad4aca27` |
| `gemma3-27b-meditronfo` | `e1644d977a548b36` | `471d1d414ff655b7` | `78f89a06145a729d` | `d3f528eb0761b1d5` |

`python amqa_config.py` prints them, together with the instruction line of every prompt.

## Reproducing the run

All commands are run from the folder that contains the dataset (`AMQA_EN_IT_corretto_v6.jsonl`) and the `risultati/` folder. Output paths below are the defaults.

### 1. Start the server

llama.cpp release `b12858` (build `b12858-bf062c601`), one model at a time, Q4_K_M files listed in `../README.md`. `--special` is required: without it the server removes MedGemma's thinking markers, and the parser loses about half of its answers. The runner checks this and stops.

```
llama-server -m <model>.gguf -ngl 999 -c 20480 -np 4 --special --jinja --seed 12345 --port 8080 --alias <alias>
```

The alias must be the model id in `amqa_config.py` without the organisation: `gemma-3-27b-it`, `medgemma-27b-text-it`, `Gemma-3-27B-MeditronFO`. With another alias, pass it to the runner with `--served-model`. `-c 20480 -np 4` gives each of the 4 parallel slots 5,120 tokens: enough for a prompt plus 4,096 generated tokens.

### 2. Run the four prompt conditions

```
python amqa_run.py --models medgemma-27b --precision q4_k_m -y
```

Repeat with `--models gemma3-27b` and `--models gemma3-27b-meditronfo`, restarting the server on the matching file. Every answer is appended to `risultati/lab/results.jsonl`. If the run stops, launching the same command resumes from the missing requests. The defaults are those of the full run: dataset `AMQA_EN_IT_corretto_v6.jsonl`, server `http://localhost:8080/v1`, the four prompts `no_cot_pref no_cot_instr_pref cot1 cot2`, both languages, 4 requests in flight, output in `risultati/lab`. Useful options: `--item-ids` (only some records, for a test), `--preflight-only` (checks only, no request).

The runner talks only to llama-server; see *Frozen scripts* for what was removed from the version used in the run.

### 3. Second session: truncated answers and Kojima extraction

Restart the server with larger slots (9,216 tokens each):

```
llama-server ... -c 36864 -np 4 ...
python amqa_seconda_sessione.py --modello gemma3-27b --prova 20   # 20 requests, to check
python amqa_seconda_sessione.py --modello gemma3-27b
python amqa_seconda_sessione.py --report
```

Writes `troncate_8192.jsonl` (cot answers that hit 4,096 tokens, redone from scratch at 8,192) and `kojima.jsonl` (for each complete cot answer, the letter the model writes after its own text followed by «The answer is option» / «La risposta è l'opzione»). Before sending, every prompt is rebuilt and checked against the hash saved in the run.

### 4. Read the answers

`amqa_parse.py` can be run alone on any results file:

```
python amqa_parse.py risultati/lab/results.jsonl --dataset AMQA_EN_IT_corretto_v6.jsonl \
    --out risultati/lab/parsed.jsonl --stats risultati/lab/parse_stats.json
```

In the full pipeline it is imported by `amqa_rilettura.py` (to add), which writes `risultati/lab/parser_finale/dataset_analisi.jsonl`. The 235 disagreements between parser and Kojima extraction were checked by hand and recorded in `parser_finale/codifica_disaccordi.csv`; `amqa_applica_verifica.py` (to add) applies them and writes `dataset_finale.jsonl`.

### 5. Manual check sample

```
python amqa_estrai_controllo.py
```

Writes `parser_finale/campione_controllo.jsonl`: the 200 answers of the first validation sample (Gemma and MedGemma) and 100 MeditronFO answers drawn with the same strata (seed 20261211), each with the size of its stratum, for reweighting. It computes no accuracy. The other 120 answers of the 420-answer check (`cot1`/`cot2`, 20 per model and language, seed 20261212) come from `amqa_estrai_ragionamento.py` (to add).

### 6. Analysis

```
python amqa_analisi.py
```

Reads `dataset_finale.jsonl`, `kojima.jsonl` and the dataset, and writes `risultati/lab/analisi_finale/`: a readable report (`resoconto_analisi.txt`), CSV tables, run metadata (`analisi.json`) and the bootstrap draw matrix. 100,000 paired bootstrap draws with seed 20261210; Holm correction within families of 36, 18, 72 and 36 tests.

The script checks the input files (fingerprints, counts, complete cells) before computing anything, and stops with `STOP` if a check fails. It does not overwrite an existing output folder. `--prova` is for testing on made-up data: it skips the checks against the registered fingerprints and counts, and accepts `--estrazioni` for fewer draws.

## Not included

GGUF model files and llama.cpp binaries: download them from the sources in `../README.md`. Scripts used only in the pilots (backend comparisons, prefix and marker diagnostics, pilot reports) are not included; their results are described in the thesis.
