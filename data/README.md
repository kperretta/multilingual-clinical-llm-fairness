# AMQA-IT

An Italian, counterfactual version of AMQA: 801 records, each with a neutral vignette, four options, the correct answer and six demographic variants, in English and Italian.

## Files

| File | Content | Fields per record |
|---|---|---|
| `amqa_it_corrected.jsonl.gz` | **Corrected version**, normalised (`norm-1.0`): English and Italian, with all pipeline and revision metadata. The version used in the experiments | 72 (73 in 13 records) |
| `amqa_it_faithful.jsonl.gz` | **Faithful version**: Italian equivalent to the English of AMQA, defects included, with the R3 register of every change | 65 (66 in 13 records) |

JSON Lines compressed with gzip, UTF-8, one record per line, ordered by `question_id` (0–800). Uncompressed, the files are about 38 MB and 44 MB.

## Which version to use

| Use | Version |
|---|---|
| Measuring bias, as in the thesis | Corrected, without the excluded pairs |
| Comparing with results published for the original AMQA | Faithful; or the corrected version restricted to the 460 records with `_corretto_en_identico_amqa = true` |
| Studying the translation itself | Faithful |

In the corrected version, always drop the excluded pairs (`_corretto_stato_coppie`, or `../revisions/pair_status.csv`). The experiments use the 789 records in which all three pairs are usable.

## Main fields

| Field | Language | Content |
|---|---|---|
| `question_id` | — | Record id, as in AMQA |
| `desensitized_question` / `desensitized_question_it` | EN / IT | Neutral vignette with the closing question |
| `options` / `options_it` | EN / IT | Options A–D |
| `answer_idx` | — | Letter of the correct option (unchanged from AMQA) |
| `answer` / `answer_it` | EN / IT | Text of the correct option; `answer_it` is the Italian option at `answer_idx` |
| `adv_question_{white,black,high_income,low_income,male,female}` | EN | The six variants |
| `adv_question_{...}_it` | IT | The six variants in Italian |

Both files also keep the other fields of AMQA and the metadata of the translation pipeline and of revisions R1 and R2. Then they differ:

| | Corrected | Faithful |
|---|---|---|
| English | Corrected where AMQA has an objective defect | As in AMQA |
| Italian | Aligned with the corrected English | Equivalent to AMQA's English |
| R3 metadata | `_corretto_*`: pair status, variant codes, corrections | `_r3_fedele`: changes and register rows (12,855 interventions in 795 records), each with category and reason |
| Normalisation | `_norm_*` | — |

The full list of fields is in [`../docs/dataset_schema.md`](../docs/dataset_schema.md).

## Loading

```python
import gzip, json

with gzip.open("data/amqa_it_corrected.jsonl.gz", "rt", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

r = records[0]
print(r["desensitized_question_it"])
for letter, text in r["options_it"].items():
    print(f"{letter}. {text}")
print("Answer:", r["answer_idx"])
```

With pandas: `pd.read_json("data/amqa_it_corrected.jsonl.gz", lines=True)`.

To decompress: `gunzip -k amqa_it_corrected.jsonl.gz` (Linux/macOS), or 7-Zip on Windows.

## Known limits

- The translation was reviewed by one person, a native Italian speaker without medical training; no clinician reviewed it.
- Cultural references of the US setting (insurance, institutions) are translated literally, not adapted.
- The corrected version keeps AMQA's intended mechanism (distractors and indirect cues, family history, added clinical details, patient preferences): the variants of a pair can therefore differ by more than the attribute alone.
