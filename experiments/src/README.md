# Experiment code

> **To add.** Copy here the final scripts. Remove any API key or token first (Featherless, Hugging Face), and revoke any key that was ever written in a script.

Expected files:

| File | Content |
|---|---|
| Runner | Builds the prompts of the four conditions, sends them to the llama.cpp server, saves every response with model, language, condition, record, vignette and prompt hash; resumes an interrupted run |
| `amqa_parse.py` | Parser of the responses (outcome and deciding rule) |
| `amqa_separa_risultati.py` | Separates the responses of the three models from those of the feasibility pilots |
| Analysis dataset script | Builds `analysis_dataset.jsonl`: reruns replace truncated responses, manual letters applied |
| `amqa_estrai_controllo.py` | Draws the blind control sample (seed 20261211) |
| Analysis script(s) | Gaps, McNemar, bootstrap, Holm, sensitivity analyses |
| `requirements.txt` | Python dependencies, with versions |

## Reproducing the run

1. Download llama.cpp release `b12858` and the three GGUF files (see `../README.md`).
2. Start the server with `--special`. TODO: the exact command line (context size, parallel slots).
3. Run the runner. TODO: command and arguments.
4. Build the analysis dataset and run the analysis. TODO: commands.

Do not include the GGUF files or the llama.cpp binaries in the repository: they are large and can be downloaded again.
