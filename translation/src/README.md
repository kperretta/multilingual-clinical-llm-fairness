# Translation pipeline code

| File | Content | Status |
|---|---|---|
| `traduci_amqa_fase1.py` | Phase 1: translation and validation of neutral vignettes and options, one retranslation with the validator's feedback, recheck | ✅ |
| `traduci_amqa_fase2.py` | Phase 2: translation of the six variants anchored to the reviewed neutral vignette, validation and flags; no retranslation | ✅ |
| `prompts_amqa_4_8.py` | Prompt module imported by both scripts. Final content: v5.9 (the file name did not change across versions; the version is in the module docstring) | ⬜ to add |
| `correggi_calchi.py` | Deterministic replacement of the calque «è stato diagnosticato con» after Phase 2 | ⬜ to add |
| `amqa_normalize.py` | Whitespace and Unicode normalisation (`norm-1.0`) of the corrected version | ⬜ to add |
| `requirements.txt` | Python dependencies | ✅ |

Comments and messages in the code are in Italian.

## Requirements

- Python 3.9 or later
- `pip install -r requirements.txt` (OpenAI SDK, used for Fireworks's OpenAI-compatible API, and `google-genai`)
- API keys in two environment variables, `FIREWORKS_API_KEY` and `GEMINI_API_KEY` (see `../../.env.example`)

## Running

The scripts read their input and output paths from the `main(...)` call at the bottom of each file. Run them from this folder, so that `prompts_amqa_4_8.py` can be imported.

**Phase 1.** Input: `AMQA_Dataset.jsonl`, the original AMQA file from https://github.com/XY-Showing/AMQA (folder `AMQA_Dataset/`). Output: `amqa_fase1_neutre_it.jsonl`.

```bash
python traduci_amqa_fase1.py
```

**Manual revision R1.** Revise `desensitized_question_it` and `options_it` in the Phase 1 output, and set `_revisione_manuale.completata` to `true` in every reviewed record. Phase 2 skips records that are not marked as reviewed, and records whose English source changed after Phase 1 (`source_hash`).

**Phase 2.** Input: `amqa_fase1_neutre_it.jsonl` after R1. Output: `amqa_fase2_avversariali_it.jsonl`.

```bash
python traduci_amqa_fase2.py
```

To try a few records first, set `n_pilota` in the `main(...)` call to a number instead of `None`.

Both scripts can be stopped and relaunched: records already in the output file are skipped. Phase 2 also keeps a cache of the translated variants (`*.campi_parziali.jsonl`), periodic backups (`backup_fase2/`) and a counter of the Gemini calls of the day; it refuses to resume an output file produced with a different configuration.

## Rate limits

The validator was used on the free tier of Google AI Studio. Both scripts wait at least 4.5 s between two Gemini calls. Phase 2 also recognises when the daily quota is exhausted and waits for the reset at midnight Pacific time (`ATTENDI_RESET_QUOTA`). Free-tier limits change over time: check the current ones before running.

## Reproducibility

Running the pipeline again will not reproduce the dataset exactly: hosted models are not fully deterministic even at temperature 0, and the published dataset also contains the manual revisions R1–R3.

The Phase 2 records store the prompt fingerprint (`prompt_impronta`) and the configuration fingerprint (`impronta_configurazione`), computed by `impronta_prompt()` and `impronta_configurazione()`. The configuration fingerprint covers the prompts, the models, the generation parameters and the attribute glossary of the deterministic check; it does not cover the rest of the script's code.
