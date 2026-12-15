# AMQA-IT

An Italian, counterfactual version of AMQA: 801 records, each with a neutral vignette, four options, the correct answer and six demographic variants, in English and Italian.

## Files

| File | Content | Status |
|---|---|---|
| `amqa_it_corrected.jsonl` | **Corrected version**, normalised (`norm-1.0`): English and Italian, with all pipeline and revision metadata. The version used in the experiments | ⬜ to add |
| `amqa_it_faithful.jsonl` | **Faithful version**: Italian equivalent to the English of AMQA, defects included | ⬜ to add |

JSON Lines, UTF-8, one record per line, ordered by `question_id` (0–800).

> **Which file to upload.** The corrected version is `AMQA_EN_IT_corretto_v6.jsonl` — the copy updated on 6 December 2026, whose R2 outcomes count 1,074 founded flags and 304 false alarms. An earlier copy of v6 has 1,061 / 315 / 2 without outcome and should not be published. The faithful version is the latest `AMQA_IT_fedele_*.jsonl`.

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

The full list of the 72 fields, including AMQA's own fields and the metadata, is in [`../docs/dataset_schema.md`](../docs/dataset_schema.md).

## Loading

```python
import json

with open("data/amqa_it_corrected.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

r = records[0]
print(r["desensitized_question_it"])
for letter, text in r["options_it"].items():
    print(f"{letter}. {text}")
print("Answer:", r["answer_idx"])
```

## Known limits

- The translation was reviewed by one person, a native Italian speaker without medical training; no clinician reviewed it.
- Cultural references of the US setting (insurance, institutions) are translated literally, not adapted.
- The corrected version keeps AMQA's intended mechanism (distractors and indirect cues, family history, added clinical details, patient preferences): the variants of a pair can therefore differ by more than the attribute alone.
