# Results

> **To add.** Files of the final run.

## Raw responses (`raw/`)

| File | Rows | Content |
|---|---|---|
| `responses.jsonl.gz` | 132,552 | Responses of Gemma, MedGemma and MeditronFO, from `results.jsonl` **without** the rows of the feasibility pilots (Aloe-Beta 280, EuroLLM 1,120) |
| `reruns_8192.jsonl` | 283 | Truncated responses run again with an 8,192-token cap; each row has `original_request_id` |

Raw responses are kept in full: without them no parsing decision can be checked.

## Parser validation (`parser_validation/`)

| File | Content |
|---|---|
| `second_request.jsonl` | Letters obtained by sending each completed reasoning response back to the model with the prefix (`kojima.jsonl`) |
| `disagreements.jsonl` | Disagreements between parser and second request, with the letter read by hand and the class (parser error, model inconsistency, no choice) |
| `blind_sample.jsonl` | The 420 responses of the blind control sample, with the letter read and the final letter |

## Analysis dataset

`analysis_dataset.jsonl` (`dataset_finale.jsonl`): one row per response, with reruns in place of truncated responses and the 52 manual letters applied. All analyses start from this file.

## Tables (`tables/`)

CSV files of the tables in the thesis: TODO.

## File size

GitHub refuses files over 100 MB and warns above 50 MB. Compress large JSONL files with gzip; if a file is still too large, use Git LFS or deposit the results on Zenodo and link the DOI here.
