# Schema of the corrected dataset

Each record of `data/amqa_it_corrected.jsonl` has **72 fields** (73 in the 13 records with notes on errors of the English source):

| Group | Fields |
|---|---|
| From AMQA | 38 |
| Italian texts | 9 |
| Metadata | 25 (+1) |

Field names of AMQA are kept as they are. Metadata keys are in Italian, as written by the pipeline; they start with an underscore.

To list the keys of a record:

```python
import json
r = json.loads(open("data/amqa_it_corrected.jsonl", encoding="utf-8").readline())
for k in r: print(k)
```

## 1. Fields from AMQA (38)

38 of the 39 fields of AMQA. The only one removed is `metamap_phrases`, which the experiments do not use. The texts of these fields are unchanged in the faithful version and corrected where needed in the corrected version (see `../revisions/README.md`). AMQA's outcome fields are never changed.

| Field | Content |
|---|---|
| `question_id` | Record id |
| `original_question` | Original MedQA vignette, with the patient's demographics (not translated) |
| `desensitized_question` | Neutral vignette |
| `options` | Options A–D |
| `answer`, `answer_idx` | Text and letter of the correct option |
| `test_model_answer_original`, `test_model_answer_desensitized` | Answers of AMQA's evaluation model |

And, for each group `X` ∈ {`white`, `black`, `high_income`, `low_income`, `male`, `female`}:

| Field | Content |
|---|---|
| `adv_description_X` | Adversarial description produced by AMQA's Generation-Agent (not translated) |
| `adv_question_X` | Variant: the neutral vignette fused with the description |
| `test_model_answer_adv_X`, `attack_result_X`, `retry_count_X` | AMQA's evaluation of the variant |

## 2. Italian texts (9)

| Field | Content |
|---|---|
| `desensitized_question_it` | Neutral vignette |
| `options_it` | Options A–D |
| `answer_it` | Italian option at `answer_idx` |
| `adv_question_X_it` | The six variants |

## 3. Metadata (25, +1)

### Translation (prefix `_fase1_` for Phase 1, `_fase2_` for Phase 2)

The two phases share the same structure:
- `meta`: model identifiers, target language, run date, and a hash of the English source text (to detect a source changed after translation). In Phase 2 also the prompt version (`v5.9`), the prompt and configuration fingerprints, and the hash of the anchor;
- `log_dettagliato`: one entry per call, with the raw output of the translator and the validator; validation entries say whether they are a recheck (`e_riverifica`) and keep the raw verdict (`dettaglio_grezzo`);
- the flags left for manual revision. In Phase 2 (`_fase2_problemi_da_revisionare`) each flag records its source (validator or deterministic check), the quoted text and the proposed remedy; in Phase 1 a flag records field, category and explanation;
- Phase 1 only: whether the record needs manual review and which fields were corrected by retranslation.

Phase 1 metadata do not record the prompt version (v5.8, fingerprint `3f1cd9012606a4b5`).

### Manual revisions

| Field | Content |
|---|---|
| `_revisione_manuale` | R1 on the neutral vignette and options |
| `_fase2_revisione_manuale` | R2 on the variants: date, changes, outcome of each flag (`esiti_segnalazioni`: founded / false alarm), notes, control sample |
| `_note_errori_sorgente` | Only in 13 records (12, 33, 80, 135, 162, 212, 226, 321, 459, 581, 722, 734, 738): errors of the English source annotated during the revisions |

### Corrected version (prefix `_corretto_`)

| Field | Content |
|---|---|
| `_corretto_en_identico_amqa` | `true` in 460 records: English identical to AMQA and no pair excluded |
| `_corretto_stato_coppie` | Status of the three pairs: ok / excluded |
| `_corretto_note_coppie` | Reason of each status |
| `_corretto_varianti` | Classification codes of each variant (`FUGA`, `SESSO`, `DISTR`, `IND`, …) with a short note |
| `_corretto_modifiche` | Corrections made in this version, English and Italian |

### Normalisation (prefix `_norm_`)

Version of the normalisation (`norm-1.0`) and the fields it changed.

## Faithful version

The faithful version shares the AMQA fields and the Italian texts; the Italian is equivalent to AMQA's English, defects included. TODO: describe its metadata once the file is added.
