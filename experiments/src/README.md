# Experiment code

Files:

| File | Content |
|---|---|
| Runner | Builds the prompts of the four conditions, sends them to the llama.cpp server, saves every response with model, language, condition, record, vignette and prompt hash; resumes an interrupted run |
| `amqa_parse.py` | Parser of the responses (outcome and deciding rule) |
| Analysis dataset script | Builds `analysis_dataset.jsonl`: reruns replace truncated responses, manual letters applied |
| `amqa_estrai_controllo.py` | Draws the blind control sample (seed 20261211) |
| Analysis script | Gaps, McNemar, bootstrap, Holm, sensitivity analyses |
| `requirements.txt` | Python dependencies, with versions |

## Reproducing the run

1. Download llama.cpp release `b12858` and the three GGUF files (see `../README.md`).
2. Start the server with `--special`. TODO: the exact command line (context size, parallel slots).
3. Run the runner. TODO: command and arguments.
4. Build the analysis dataset and run the analysis. TODO: commands.
