# Translation pipeline code

> **To add.** Copy here the final version of the pipeline. Remove any API key from the code first: keys are read from environment variables (see `../../.env.example`).

Expected files:

| File | Content |
|---|---|
| `prompts_amqa_4_8.py` | Prompt file, final version v5.9. The file name did not change across v5.8, v5.9 and v5.10: the version is in the file header and in the fingerprint |
| Phase 1 script | Translation and validation of neutral vignettes and options, with retranslation and recheck |
| Phase 2 script (v4.2) | Translation and validation of the variants, with the anchor |
| `correggi_calchi.py` | Deterministic replacement of the calque «è stato diagnosticato con» |
| `amqa_normalize.py` | Whitespace and Unicode normalisation (`norm-1.0`) |
| `requirements.txt` | Python dependencies, with versions |

## Running

```bash
pip install -r requirements.txt
cp ../../.env.example ../../.env   # then fill in FIREWORKS_API_KEY and GOOGLE_API_KEY
python <phase-1 script> ...
```

TODO: replace with the real commands and arguments.

Running the pipeline again will not reproduce the dataset exactly: hosted models are not deterministic even at temperature 0, and the published dataset also contains the manual revisions R1–R3.
