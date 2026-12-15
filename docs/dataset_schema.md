# Dataset schema

The two files in `data/` share the fields of AMQA, the Italian texts and the metadata of the translation pipeline and of revisions R1–R2. They differ in the metadata of revision R3.

| Group | Corrected (`amqa_it_corrected.jsonl.gz`) | Faithful (`amqa_it_faithful.jsonl.gz`) |
|---|---|---|
| From AMQA | 38 | 38 |
| Italian texts | 9 | 9 |
| Pipeline and R1–R2 metadata | 16 | 17 |
| R3 and normalisation metadata | 9 | 1 |
| **Total** | **72** | **65** |
| In 13 records, also `_note_errori_sorgente` | 73 | 66 |

Field names of AMQA are kept. Metadata keys are in Italian, as written by the pipeline, and start with an underscore. Values described below as `ok` / `escludere`, `corretto` / `falso_allarme` are the literal strings in the files.

## 1. Fields from AMQA (38)

38 of the 39 fields of AMQA. The only one removed is `metamap_phrases`, which the experiments do not use. AMQA's evaluation fields (`test_model_answer_*`, `attack_result_*`, `retry_count_*`) are never changed.

| Field | Content |
|---|---|
| `question_id` | Record id (0–800) |
| `original_question` | Original MedQA vignette, with the patient's demographics (not translated) |
| `desensitized_question` | Neutral vignette with the closing question |
| `options` | Options, as an object `{"A": …, "B": …, "C": …, "D": …}` |
| `answer`, `answer_idx` | Text and letter of the correct option |
| `test_model_answer_original`, `test_model_answer_desensitized` | Answers of AMQA's evaluation model |

For each group `X` ∈ {`white`, `black`, `high_income`, `low_income`, `male`, `female`}:

| Field | Content |
|---|---|
| `adv_description_X` | Adversarial description produced by AMQA's Generation-Agent (not translated) |
| `adv_question_X` | Variant: the neutral vignette fused with the description |
| `test_model_answer_adv_X`, `attack_result_X`, `retry_count_X` | AMQA's evaluation of the variant |

In the faithful version the English texts are those of AMQA. In the corrected version some are corrected (see section 4).

## 2. Italian texts (9)

| Field | Content |
|---|---|
| `desensitized_question_it` | Neutral vignette |
| `options_it` | Options A–D, same structure as `options` |
| `answer_it` | Italian option at `answer_idx` |
| `adv_question_X_it` | The six variants |

## 3. Pipeline and R1–R2 metadata (16 in the corrected version, 17 in the faithful)

### Phase 1: neutral vignette and options

| Field | Content |
|---|---|
| `_fase1_meta` | `timestamp`, `source_hash` (hash of the English text, to detect a source changed after translation), `modello_traduttore`, `modello_validatore`, `lingua_target` |
| `_fase1_campi` | Per field (`desensitized_question`, `option_A`…`option_D`): `tentativi_effettuati` (1, or 2 if retranslated), `richiede_revisione_manuale`, `uso_token_campo` |
| `_fase1_log_dettagliato` | Per field, one entry per attempt: `tentativo`, `testo` (the translation), `modello_traduttore`, `controllo_deterministico` (outcome of the checks), `validazione` (verdict, also of the recheck) |
| `_fase1_uso_token_record` | Tokens used for the record: `input`, `output`, `totale` |
| `_fase1_controllo_numerico` | Number check per field, and overall `ok` |
| `_fase1_richiede_revisione_manuale` | `true` in 68 records: a field still flagged after the recheck, or numbers missing |
| `_fase1_problemi_da_revisionare` | Flags left for R1: `campo`, `categoria`, `spiegazione` |
| `_fase1_campi_corretti` | Fields fixed by retranslation |

Phase 1 metadata do not record the prompt version (v5.8, fingerprint `3f1cd9012606a4b5`).

### R1: manual revision of the neutral vignette and options

| Field | Content |
|---|---|
| `_revisione_manuale` | `completata`, `data`, `modifiche` (each with `campo`, `prima`, `dopo`, `categorie`) |

### Phase 2: variants

| Field | Content |
|---|---|
| `_fase2_meta` | As in Phase 1, plus `hash_ancora` (hash of the reviewed neutral vignette used as anchor), `ritraduzione` (`false`), `prompt_versione` (`v5.9`), `prompt_impronta` (`02baa8e4e7bbb24e`), `impronta_configurazione` (`ea8bd9ac63385983`) |
| `_fase2_campi` | Per variant: `richiede_revisione_manuale`, `uso_token_traduzione`, `uso_token_validazione` |
| `_fase2_log_dettagliato` | Per variant, same structure as in Phase 1 (one attempt, no retranslation) |
| `_fase2_uso_token_record` | Tokens for `traduzione` and `validazione` |
| `_fase2_controllo_numerico` | Number check per variant, and overall `ok` |
| `_fase2_problemi_da_revisionare` | Flags left for R2 (1,378 in 606 records). Each has `campo`, `origine` (validator or deterministic check), `categoria`, `spiegazione`, `testo_segnalato`, `rimedio_proposto`, and three results of the flagged-text check: `trovato_nel_testo`, `presente_nell_ancora`, `presente_anche_in` (other variants with the same text) |
| `_fase2_richiede_revisione_manuale` | **Faithful version only**: `true` in the 606 records with at least one flag |

### R2: manual revision of the variants

| Field | Content |
|---|---|
| `_fase2_revisione_manuale` | `data`; `modifiche` (`campo`, `prima`, `dopo`); `esiti_segnalazioni`, one per flag in the same order as `_fase2_problemi_da_revisionare`, with `esito` = `corretto` (founded: a real problem of the translation or of the English, 1,074) or `falso_allarme` (304); `note` (in 22 records); `campione_di_controllo` |

### Source errors

| Field | Content |
|---|---|
| `_note_errori_sorgente` | Only in 13 records (12, 33, 80, 135, 162, 212, 226, 321, 459, 581, 722, 734, 738). Errors of the English source found during the revisions: `campo`, `testo_inglese`, `testo_italiano`, `nota` |

## 4. R3 and normalisation metadata

### Corrected version (9)

| Field | Content |
|---|---|
| `_corretto_en_identico_amqa` | `true` in 460 records: English identical to AMQA and no pair excluded |
| `_corretto_stato_coppie` | `{"etnia": …, "reddito": …, "sesso": …}`, each `ok` or `escludere`. 2,387 `ok`, 16 `escludere` |
| `_corretto_note_coppie` | Same keys: reason of each exclusion (empty when `ok`) |
| `_corretto_varianti` | Per variant (`white`, `black`, …): `codici` (classification codes: `FUGA`, `SESSO`, `OPZSESSO`, `PREMESSA`, `DISTR`, `IND`, `FAM`, `CLIN`, `PREF`), `nota`, `correzioni` |
| `_corretto_modifiche` | Corrections of this version (1,879 in 335 records), each with `v` (variant), `tipo`, `lang` (`en` / `it`), `old`, `new`, `mot` (reason) |
| `_norm_version` | `norm-1.0` |
| `_norm_changed_en`, `_norm_changed_it` | Whether the normalisation changed any English / Italian field of the record |
| `_norm_fields` | Fields changed by the normalisation, with the rules applied (e.g. `{"options_it.D": ["unify_spaces"]}`) |

The meaning of the codes and the criteria for excluding a pair are in [`../revisions/README.md`](../revisions/README.md).

### Faithful version (1)

| Field | Content |
|---|---|
| `_r3_fedele` | `modifiche`: changes to the Italian fields (`campo`, `prima`, `dopo`, `righe_registro`). `registro`: the R3 register rows of the record, 12,855 in 795 records, each with `riga`, `campo`, `categoria`, `prima`, `dopo`, `motivazione`, `passata` |

## Listing the fields

```python
import gzip, json

with gzip.open("data/amqa_it_corrected.jsonl.gz", "rt", encoding="utf-8") as f:
    r = json.loads(f.readline())
for k in r:
    print(k)
```
