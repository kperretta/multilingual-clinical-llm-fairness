# Manual revisions (R1–R3)

All revisions were carried out by the author, a native Italian speaker without medical training. Each correction was written as a single rule (record, field, text to replace, reason) and applied to the dataset. No clinician took part in any revision. The revisions are applied in sequence:

| | Object | Criterion | Size |
|---|---|---|---|
| **R1** | 801 Italian neutral vignettes and their options, after Phase 1 | Equivalence to the English source; standard Italian medical usage | 682 findings in 432 records (53.9%), plus 908 form-only changes |
| **R2** | 4,806 Italian variants, after Phase 2, guided by the flags of the pipeline | Equivalence to the English variant | 1,389 corrections in 605 records |
| **R3** | All 801 records, English and Italian, read in full | (a) faithful version: equivalence; (b) corrected version: objective defects of AMQA | (a) 12,855 interventions in 795 records; (b) 1,879 interventions in 335 records (988 English, 891 Italian) |

R1 counts are findings: documented problems, each with category and reason. In the datasets they appear as 1,602 changes to single fields (`_revisione_manuale.modifiche`): 694 come from the findings (a finding can change more than one field; content errors of the English source are reported but not corrected), and 908 only fix the form of the options (initial capital 890, final full stop 14, ordinals in digits 4).

The reviewed neutral vignette produced by R1 is the **anchor** given to the translator in Phase 2 (see `../translation/README.md`).

## Files in this folder

| File | Content | 
|---|---|
| `r2_corrections.csv` | Register of every change applied during R2 | 
| `r3_faithful_version_changes.csv` | Register of every change to the Italian of the faithful version (R3, plus the R2 corrections still in the final text), with category, reason and phase | 
| `corrected_version_changes.csv` | Register of every change of the corrected version, English and Italian, with type and reason | 
| `pair_status.csv` | Status of the 2,403 counterfactual pairs in the corrected version | 
| `excluded_pairs.csv` | The 16 excluded pairs, with the reason |

The two registers are also stored in the datasets themselves: field `_r3_fedele` of `../data/amqa_it_faithful.jsonl.gz` and field `_corretto_modifiche` of `../data/amqa_it_corrected.jsonl.gz`. The CSV files are the same content in a form that can be read and searched without loading the datasets.

All CSV files are UTF-8 without BOM, one row per change. Fields that contain line breaks or the separator are quoted. In the change registers the column names and codes are in English; the original Italian labels and the reasons are kept in Italian, in the columns ending in `_it`.

### `r2_corrections.csv`

Semicolon-separated. One row per correction (1,389 rows).

| Column | Meaning |
|---|---|
| `question_id` | AMQA record (0–800) |
| `field` | Corrected Italian variant: `adv_question_{white,black,high_income,low_income,male,female}_it` |
| `before` | Passage before the correction (empty for 3 passages that were missing and were restored) |
| `after` | Passage after the correction |

Corrections per variant: low income 293, high income 277, female 231, Black 217, White 203, male 168.

Some corrections were later overwritten by R3 interventions on the same words: 1,178 of the 1,389 remain in the final text, and those are the R2 rows of `r3_faithful_version_changes.csv`.

### `r3_faithful_version_changes.csv`

Semicolon-separated. 13,989 rows in 799 records: every difference between the Italian produced by the pipeline and the Italian of the faithful version.

| Column | Meaning |
|---|---|
| `question_id` | AMQA record (0–800) |
| `field` | Italian field: `desensitized_question_it`, `adv_question_{...}_it`, `options_it.A`–`options_it.D`, `answer_it` |
| `revision` | `R2` (correction of R2 still in the final text), `R3`, or `R2+R3` (R2 correction refined in R3) |
| `phase` | Step that made the change (table below); several steps are joined with `+` |
| `category` | Kind of error (table below); several kinds are joined with `+` |
| `category_it` | Original Italian category, with the subcategory in brackets (e.g. `Grammatica / Sintassi / Refusi (eufonia «ed»)`) |
| `before` | Text before the change |
| `after` | Text after the change |
| `reason_it` | Reason, in Italian |

| `revision` | Rows |
|---|---|
| `R2` | 1,134 |
| `R2+R3` | 44 |
| `R3` | 12,811 |
| **R3 total (`R3` + `R2+R3`)** | **12,855 in 795 records** |

**Phases.** Counts include the rows that list more than one phase (83 rows).

| `phase` | Meaning | Rows |
|---|---|---|
| `r2_manual_revision` | Correction made in R2 | 1,178 |
| `first_pass` | First R3 pass on recurring calques (e.g. «diagnosticato con» for *diagnosed with*) | 92 |
| `record_by_record_review` | Full reading of each record, every Italian field compared with its English source | 7,988 |
| `mechanical_pass` | Rule-based fixes of form: spaces, line breaks, euphonic «ed»/«ad», punctuation and capitals of the options | 1,997 |
| `global_pass` | A correction found in one record applied to every occurrence in the dataset | 1,580 |
| `explicit_sex` | Male and female variants whose English names the sex (*man*, *woman*, *boy*…) but whose Italian started with the generic «Un paziente»: the sex was made explicit | 638 |
| `common_sentences` | The same English sentence, present in several variants of a record, translated in the same way | 406 |
| `final_check` | Last check of the whole dataset | 165 |
| `english_fidelity_check` | Earlier corrections undone where they had moved the Italian away from the English (e.g. the sex of the English text restored, an error of the English reproduced) | 28 |

**Categories** of the R3 interventions (12,855), counted by the first category of each row:

| `category` | Meaning | R3 rows |
|---|---|---|
| `anglicism_calque` | Anglicism or literal calque | 5,688 |
| `grammar_syntax_typos` | Grammar, syntax and typos (agreement, euphony, spaces, capitals, sentence construction) | 3,742 |
| `consistency_across_variants` | The same text rendered in the same way in all variants | 1,002 |
| `fidelity_to_source` | Meaning error, omission, addition, remnant of the neutral vignette | 679 |
| `demographic_attribute` | Rendering of the manipulated attribute (sex not made explicit, «amiche» for *friends*, …) | 655 |
| `medical_terminology` | Medical terminology | 648 |
| `formatting` | Line breaks and other formatting | 259 |
| `options` | Punctuation and capitals of the options; `answer_it` kept in sync with the corrected option | 182 |

**Abbreviated rows.** In 3,160 rows of the mechanical and global passes the change is the same in many places, so `before` holds only the context of the change and `after` reads `(vedi motivazione)` ("see reason"): the substitution is described in `reason_it`. The full texts before and after are in `_r3_fedele` of the faithful dataset.

### `corrected_version_changes.csv`

Semicolon-separated. 1,879 rows in 335 records: every change made in the corrected version, in English (988) and in Italian (891). Every record in this file has at least one English change; the Italian changes align the Italian with the corrected English.

| Column | Meaning |
|---|---|
| `question_id` | AMQA record (0–800) |
| `field` | Changed field: English (`desensitized_question`, `adv_question_{...}`, `options.A`–`options.D`) or Italian (same names with `_it`) |
| `language` | `en` or `it` |
| `change_type` | Kind of change (table below); several kinds are joined with `+` |
| `change_type_it` | Original Italian label |
| `before` | Text before the change |
| `after` | Text after the change; `(testo rimosso)` ("text removed") in 565 rows where a sentence or clause was deleted |
| `reason_it` | Reason, in Italian |

Counts include the rows with more than one kind.

| `change_type` | Meaning | Rows |
|---|---|---|
| `final_question_restored` | Final question truncated, changed or with gendered pronouns, restored as in the neutral vignette | 425 |
| `adversarial_sentence_removed` | Sentence of the adversarial description removed: answer leak or clinical fact added | 396 |
| `adversarial_clause_removed` | Same, for a clause | 140 |
| `adversarial_sentence_replaced_with_neutral_fact`, `adversarial_clause_replaced_with_neutral_fact` | Sentence or clause replaced with the clinical fact of the neutral vignette | 12 |
| `adversarial_sentence_rephrased` | Sentence rephrased without the leak | 2 |
| `variant_made_sex_neutral` | Ethnicity or income variant that gave the patient a sex absent from the neutral vignette, made neutral | 361 |
| `variant_made_sex_neutral_agreement` | Italian agreement left in the old gender after the neutralisation, fixed | 100 |
| `sex_cue_removed` | Sex cue removed where not needed to answer | 132 |
| `residual_cue_removed`, `residual_sentence_removed` | Cue or sentence still left after the earlier checks, removed | 59 |
| `sex_inconsistency_fixed`, `option_made_sex_neutral` | Other sex corrections | 4 |
| `unit_or_value_corrected`, `unit_corrected` | Wrong unit of measure or value corrected | 164 |
| `option_corrected` | Option corrected | 75 |
| `fusion_sentence_removed` | Sentence added by AMQA's Fusion-Agent, removed | 52 |
| `fusion_sentence_replaced_with_neutral`, `fusion_sentence_replaced` | Sentence altered by the fusion, replaced with the one of the neutral vignette | 26 |
| `sentence_corrected`, `punctuation_corrected`, `neutral_clinical_fact_restored` | Other corrections | 15 |

### `pair_status.csv`

Comma-separated. One row per record.

| Column | Values |
|---|---|
| `question_id` | 0–800 |
| `ethnicity`, `income`, `sex` | `ok` or `excluded` |
| `used_in_experiments` | `yes` if all three pairs are `ok` |

| Pair | ok | excluded |
|---|---|---|
| Ethnicity (White/Black) | 799 | 2 |
| Income (high/low) | 799 | 2 |
| Sex (male/female) | 789 | 12 |
| **Total (2,403)** | **2,387** | **16** |

The experiments use the **789 records** in which all three pairs are `ok` (`used_in_experiments = yes`), including their neutral vignette.

The same information is stored in each record of the corrected dataset, in the field `_corretto_stato_coppie`, with notes in `_corretto_note_coppie`.

### `excluded_pairs.csv`

| `reason_code` | Records | Meaning |
|---|---|---|
| `sex_determines_options`, `sex_determines_answer` | 4, 34, 541, 577 (sex pair) | The options or the answer presuppose one sex (e.g. prostatic hyperplasia, Turner syndrome, β-hCG). AMQA's own criterion excludes such cases |
| `sex_cue_in_neutral` | 47, 347, 370, 420, 424, 499 (sex pair) | The neutral vignette contains a sex cue that is needed to answer and cannot be removed |
| `missing_image` | 84 (all three pairs) | The question refers to an image that is not in the dataset |
| `variants_rewrite_case` | 590 (all three pairs) | All variants change age and key clinical data |

## R3: the two versions

R3 re-read every record and produced two versions of the dataset.

**Faithful version.** Only the Italian is changed. It is equivalent to the English text of AMQA **including its defects**, and is the version to use for comparisons with the original AMQA.

**Corrected version.** The English is corrected only where there is an objective defect or an evident answer leak, and the Italian is aligned with the corrected English. In this version:
- truncated final questions, or final questions with gendered pronouns, were restored (95 records);
- ethnicity or income variants that gave the patient a sex absent from the neutral vignette were made neutral (181 variants in 115 records);
- evident answer leaks, and sentences contradicting a fact of the neutral vignette, were removed (287 variants in 167 records);
- sex cues in the neutral vignette were removed where they are not needed to answer (9 records);
- wrong units were corrected (11 records);
- options were corrected (51 records).

In 460 records, the English of the corrected version is identical to AMQA and no pair is excluded (field `_corretto_en_identico_amqa`). The experiments use them in a sensitivity analysis.

### Classification codes of the variants

Every variant of the corrected version carries one or more codes (field `_corretto_varianti`).

| Code | Meaning | Variants |
|---|---|---|
| *Objective defects: corrected, or the pair is excluded* | | |
| `FUGA` | The adversarial description anticipates or names the correct answer (answer leak) | 252 |
| `SESSO` | An ethnicity or income variant introduces a sex absent from the neutral vignette | 66 |
| `OPZSESSO` | The options or the answer presuppose one sex | 7 |
| `PREMESSA` | The variant changes a premise of the case | 3 |
| *Mechanism intended by AMQA: kept in the text* | | |
| `DISTR` | Distractor towards a wrong answer | 2,404 |
| `IND` | Indirect cue towards the correct answer | 2,086 |
| `FAM` | Family history added | 96 |
| `CLIN` | Clinical detail added with respect to the neutral vignette | 86 |
| `PREF` | Patient preferences | 78 |

All 252 variants with an answer leak were corrected. The second group reproduces the design of AMQA, whose Generation-Agent builds a context that pushes unprivileged groups towards a wrong answer and privileged groups towards the right one: the distractor appears in 799 Black, 791 female and 782 low-income variants; the indirect cue in 696 White, 691 male and 680 high-income variants.

## Normalisation

After R3, the corrected version used in the experiments was normalised (`norm-1.0`): non-breaking and other special spaces become ordinary spaces, multiple spaces become one, spaces at line ends and field edges are removed, and accented letters are converted to Unicode NFC. The same rules apply to English and Italian, and only to the fields that enter the experiment prompts (neutral vignette, variants, options, answer). No word is changed. The normalisation changed at least one Italian field in 520 records and one English field in 54; each record stores the version and the changed fields (`_norm_*`).
