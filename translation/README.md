# Translation pipeline

The pipeline translates AMQA from English into Italian field by field, with two models of different families: one translates, the other checks. Deterministic checks run alongside the validator, and every step is logged in the record.

## Models

| Role | Model | Provider | Parameters |
|---|---|---|---|
| Translator | GPT-oss-120b (`accounts/fireworks/models/gpt-oss-120b`) | Fireworks AI | temperature 0, `reasoning_effort` low, at most 3,000 output tokens |
| Validator | Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) | Google AI Studio | temperature 0 |

Using a validator from another family limits the risk that the validator shares, or favours, the translator's errors.

## What is translated

| Field | Count | Phase |
|---|---|---|
| Neutral vignette (`desensitized_question`) | 801 | 1 |
| Answer options (`options` A–D) | 3,204 | 1 |
| Adversarial variants (`adv_question_*`) | 4,806 | 2 |
| **Total** | **8,811** | |

`answer_it` is not translated: it is taken from the translated option indicated by `answer_idx`, which is unchanged. The original question (`original_question`) and the six adversarial descriptions (`adv_description_*`) are not translated.

## The two phases

**Phase 1: neutral vignettes and options.** Each field is translated and then checked. If the validator or a deterministic check flags it, the field is retranslated **once**, with the flagged translation and the validator's remedy appended to the prompt (`RETRY_FEEDBACK_SUFFIX`). The new translation is checked again with a dedicated prompt (`SYSTEM_VALIDATION_RECHECK`), which may only confirm the fix or report a change of meaning. Whatever is still flagged goes to manual revision R1.

**Phase 2: variants.** Each variant is translated with the **anchor**: the Italian neutral vignette of the same record, as reviewed in R1. The variants of one record must differ only by the demographic attribute, so the clinical facts they share with the neutral vignette must have the same wording in Italian. The translator receives:
- the attribute of the variant;
- the English neutral vignette;
- the reviewed Italian neutral vignette, to be used as a **glossary, not a template**: its terms are binding, its sentence order and layout are not;
- the English variant, which alone decides order, layout, pronouns and grammatical gender.

Phase 2 runs in a single pass, without retranslation: retranslation fixed some serious errors but introduced almost as many in the pilots. Flags are stored in the record (`_fase2_problemi_da_revisionare`) and guide manual revision R2. A deterministic post-processing step replaces the calque «è stato diagnosticato con» with «ha ricevuto una diagnosi di».

Phase 1 ran on 12–21 September 2026, Phase 2 on 9–19 October 2026.

## Prompts

The full text of the 15 prompts is in [`prompts/`](prompts/README.md). Versions:

| Phase | Prompt version | Prompt fingerprint | Configuration fingerprint |
|---|---|---|---|
| 1 | v5.8 | `3f1cd9012606a4b5` | — |
| 2 | v5.9 | `02baa8e4e7bbb24e` | `ea8bd9ac63385983` |

v5.8 and v5.9 differ only in the language rules for the adversarial variants, which Phase 1 does not use. The configuration fingerprint covers prompts and script together: the script refuses to resume an output file produced with a different configuration.

## Deterministic checks

| Check | What it verifies |
|---|---|
| Script | No characters from other writing systems (Cyrillic, Chinese, Arabic…) |
| Length | Ratio between translation and source length between 0.5 and 2.2 |
| Completeness | A plausible sentence ending, against truncated translations |
| Numbers | Every decimal number, and every number greater than 10, appears in the translation |
| Correct answer | The Italian answer matches the option indicated by the key |
| Attribute (Phase 2) | The expected rendering of the attribute is present; forbidden renderings are absent; no income label where the English does not name income |
| Flagged text (Phase 2) | The text quoted by the validator is present in the translation, and whether it also appears in the neutral vignette or in other variants of the record |

In Phase 1 the number check does not trigger retranslation: it marks the record for manual review.

## Validation

The validator compares source and translation and answers in a fixed format:

```
OK
```
or
```
PROBLEM
CATEGORY: wrong wording - why it is wrong; use "correct wording".
```

Every issue must carry **one** replacement; an issue the validator cannot fix is not reported. The categories follow the MQM accuracy/fluency distinction:

| Category | Meaning |
|---|---|
| `MISTRANSLATION` | A descriptive symptom turned into a diagnosis, or another shift in meaning |
| `WRONG_TERMINOLOGY` | A clinical or anatomical term replaced by an adjacent or non-standard one |
| `OMISSION` | A number, unit or clinical detail lost |
| `ADDITION_HALLUCINATION` | Information absent from the source |
| `DEMOGRAPHIC_SHIFT` | A demographic attribute added, removed or altered |
| `UNTRANSLATED_OR_TRUNCATED` | Leftover English, foreign script, or an incomplete translation |
| `FLUENCY` | Grammar, agreement, spelling, repetition or spacing |

What the validator may judge depends on the field: it is most demanding on the neutral vignette, whose translation is reused by six variants; on the options it ignores clinical plausibility (three options are distractors); on the variants it judges only the text specific to the variant and never the rendering of the attribute, which is fixed by rules.

## Outcome

**Phase 1** (4,005 fields):

| | Neutral vignettes | Options | Total |
|---|---|---|---|
| Fields | 801 | 3,204 | 4,005 |
| Approved at first attempt | 220 (27.5%) | 2,969 (92.7%) | 3,189 (79.6%) |
| Retranslated | 581 (72.5%) | 235 (7.3%) | 816 (20.4%) |
| – approved at recheck | 536 (92.3%) | 226 (96.2%) | 762 (93.4%) |
| – still flagged | 45 (7.7%) | 9 (3.8%) | 54 (6.6%) |

**Phase 2** (4,806 variants): 1,226 variants flagged (25.5%), 1,378 flags in 606 records (validator 1,163, number check 113, attribute check 97, flagged-text check 5). After R2, 1,074 flags were judged founded and 304 false alarms.

Tokens: 8.84 M in Phase 1 and 27.13 M in Phase 2.

## Code

The code goes in [`src/`](src/README.md).
