# Manual revisions (R1–R3)

All revisions were carried out by hand by the author, a native Italian speaker without medical training. They are applied in sequence:

| | Object | Criterion | Size |
|---|---|---|---|
| **R1** | 801 Italian neutral vignettes and their options, after Phase 1 | Equivalence to the English source; standard Italian medical usage; uniform conventions C1–C8 for recurring expressions | 682 interventions in 432 records (53.9%) |
| **R2** | 4,806 Italian variants, after Phase 2, guided by the flags of the pipeline | Equivalence to the English variant | 1,389 corrections in 605 records |
| **R3** | All 801 records, English and Italian, read in full | (a) faithful version: equivalence; (b) corrected version: objective defects of AMQA | (a) 12,855 interventions in 795 records; (b) 1,879 interventions in 335 records (988 English, 891 Italian) |

The reviewed neutral vignette produced by R1 is the **anchor** given to the translator in Phase 2 (see `../translation/README.md`).

## Files in this folder

| File | Content | Status |
|---|---|---|
| `r2_corrections.csv` | R2 correction log | ✅ |
| `pair_status.csv` | Status of the 2,403 counterfactual pairs in the corrected version | ✅ |
| `excluded_pairs.csv` | The 16 excluded pairs, with the reason | ✅ |
| R3 register | Every R3 intervention of the faithful version (12,855), with category and reason, is stored in the dataset itself: field `_r3_fedele` of `../data/amqa_it_faithful.jsonl.gz`. The corrections of the corrected version are in `_corretto_modifiche` of `../data/amqa_it_corrected.jsonl.gz` | ✅ |
| `r1_review_report.md` | R1 interventions and conventions C1–C8 | ⬜ optional |

### `r2_corrections.csv`

Semicolon-separated, UTF-8. One row per correction (1,389 rows); fields containing line breaks or semicolons are quoted.

| Column | Meaning |
|---|---|
| `question_id` | AMQA record (0–800) |
| `field` | Corrected Italian variant: `adv_question_{white,black,high_income,low_income,male,female}_it` |
| `before` | Passage before the correction (empty for 3 passages that were missing and were restored) |
| `after` | Passage after the correction |

Corrections per variant: low income 293, high income 277, female 231, Black 217, White 203, male 168.

Some corrections were later overwritten by R3 interventions on the same words: 1,178 of the 1,389 remain in the final text.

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
- ethnicity or income variants that gave the patient a sex absent from the neutral vignette were made neutral (123 records);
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
