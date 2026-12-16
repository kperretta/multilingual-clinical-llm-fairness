# Results

Files of the final run. SHA-256 values are computed on the uncompressed content.

## Raw responses (`raw/`)

| File | Rows | Content |
|---|---|---|
| `responses_<model>_<language>.jsonl.gz` | 22,092 each, 132,552 in all | Responses of Gemma (`gemma3-27b`), MedGemma (`medgemma-27b`) and MeditronFO (`gemma3-27b-meditronfo`), in English and Italian, without the rows of the feasibility pilots |
| `reruns_8192.jsonl.gz` | 283 | Reasoning responses truncated at 4,096 tokens, run again with an 8,192-token cap; each row has `original_request_id` |

The six response files are one file split by model and language; sorting their rows by `timestamp` gives back the original order (SHA-256 `daf81f02…`). Raw responses are kept in full: without them no parsing decision can be checked.

## Parser validation (`parser_validation/`)

See `parser_validation/README.md`: second-request letters (Kojima et al., 2022), the 235 disagreements with their manual coding, the report of the final re-reading, and the 420 responses of the blind control.

## Analysis datasets

| File | Rows | SHA-256 | Content |
|---|---|---|---|
| `analysis_dataset_parser_only.jsonl.gz` | 132,552 | `3947ba7d…` | One row per response, with reruns in place of truncated responses and the letter of the parser |
| `analysis_dataset.jsonl.gz` | 132,552 | `a7a5eb22…` | The same rows with the 52 letters corrected by hand (`lettera_finale`, `fonte_lettera`). All analyses start from this file |

## Analysis (`analysis/`)

Tables and report of the statistical analysis; see `analysis/README.md`.
