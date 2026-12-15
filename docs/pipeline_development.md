# How the translation pipeline was developed

The final pipeline (`../translation/README.md`) is the result of four architectures and 25 pilots, followed by trial runs before each of the two translation phases. This page lists them; the thesis (Chapter 3) explains the main decisions.

**Numbering.** The first number changes when the structure of the pipeline changes; the second counts iterations on prompts and parameters. F1 and F2 are the trial runs of Phase 1 and Phase 2.

**Reading the table.** *Records* is the size of the sample; each AMQA record has 11 fields to translate (neutral vignette, four options, six variants). Unless stated otherwise, *first attempt* is the share of fields approved without retranslation, and *residual* the share still flagged at the end of the correction cycle. Samples are small, so percentages are indicative. Pilots up to 4.1 are documented in the author's internship reports; later ones are reconstructed from run logs and working notes. n.a. = not available.

## Pipeline 1 — adapting the demographic descriptions and fusing them again with the vignette

| Pilot | Records | Change | Result | Decision |
|---|---|---|---|---|
| 1.1 | 20 | Translation with llama-3.1-8b-instant | Serious terminology errors; validation verdicts unreadable because of reasoning blocks | Model dropped |
| 1.2 | 10 | qwen3-32b as main translator | 4 errors in 40 options, e.g. «ipotrofia» for *hyperplasia* | Model replaced |
| 1.3 | 20 | llama-3.3-70b for translation, gpt-oss-120b for adaptation and fusion | Answer suggested in some variants, geographic context altered, proper names added; 9 records translated by two models | Fusion abandoned |

## Pipeline 2 — translating the already fused variants; the translator checks itself

| Pilot | Records | Change | Result | Decision |
|---|---|---|---|---|
| 2.1 | 20 | Direct translation of the variants; cascades with gpt-oss-120b and qwen3.6-27b | Serious errors concentrated in variants translated by qwen3.6-27b (characters from other alphabets, symptoms rendered as diagnoses) | gpt-oss-120b for all fields |
| 2.2 | 11 | Temperature 0; separate system and user messages; rules derived from errors; deterministic checks | Residual errors mostly grammatical; daily quota exhausted after 11 records | Configuration kept |
| 2.3 | n.a. | gpt-oss-120b on another provider (Replicate) | n.a. | gpt-oss-120b confirmed |

## Pipeline 3 — independent validator (Gemini 3.5 Flash-Lite) and retranslation cycle

| Pilot | Records | Change | Result | Decision |
|---|---|---|---|---|
| 3.1 | 12 | Validator from another family; 7-category taxonomy; at most one retranslation per field | 60.6% first attempt, 14.4% residual; 14 of 33 verdicts unreadable | Architecture adopted |
| 3.2 | 2 | Several fields translated and checked in one call | Missing keys, truncations, repetitions; run interrupted | Discarded |
| 3.3 | 8 | Tolerant parser; ban on visible reasoning; token logging | 0 of 54 verdicts unreadable; 54.5% first attempt, 15.9% residual | Adopted |
| 3.4 | 12 | No change, new records | 68.2% first attempt, vs. 54.5% in 3.3 | Later comparisons on the same records |
| 3.5 | 8 | Four new rules; validator checklist; dedicated prompt for options | Residual from 15.9% to 27.3%; demographic attribute left in English | Only the options prompt kept |
| 3.6 | n.a. | Rules in positive form; context removed from validation; more emphasis on terminology | Context-driven flags from 6 to 0; terminology flags from 8 of 88 to 19 of 44 fields; 29.5% residual | Terminology emphasis discarded |
| 3.7 | n.a. | Selective restoration of useful changes; one remedy per flag | Recovery after retranslation from 57.9% to 63.4%; 5 of 15 residuals caused by the validator | Adopted |
| 3.8 | 8 | Dedicated recheck prompt | Recovery 94.7%, 2.3% residual; about 26 real errors found by manual review | Adopted; manual review needed |

## Pipeline 4 — anchoring the variants to the neutral vignette

| Pilot | Records | Change | Result | Decision |
|---|---|---|---|---|
| 4.1 | 7 | Anchoring to the approved neutral vignette | Divergences between variants from 2.88 to 1.29 per record; structural copying in 8 of 77 fields | Adopted |
| 4.2 | 7 | Reference framed as "glossary, not template" | Structural copying solved; 3.9% residual; divergences back to 2.00 per record, none on clinical terms | Adopted |
| 4.3 | 6 | Dedicated validation for options | 0 residual in 66 fields; vignettes truncated by the 1,500-token limit | Adopted; limit raised to 3,000 |
| 4.4 | n.a. | Flagging threshold ("would it mislead a clinician?") | Flags from 22.7% to 32.5% of fields; validator proposed non-existent renderings | Discarded |
| 4.5 | n.a. | Back to 4.3 with the 3,000-token limit | 0 residual, but *mottled* rendered in 4 different ways across the variants of one record | Basis for 4.6 |
| 4.6 | n.a. | Dedicated validation for adversarial variants | *mottled* with a single rendering; 0 critical errors in 33 reviewed fields | Adopted |
| 4.7 | n.a. | Stricter validation of neutral vignettes | 80.5% first attempt, 1.3% residual; attribute rendering altered at the validator's request | Revised |
| 4.8 | 8 | Judgement on the attribute rendering removed from the validator | Ethnicity flags disappeared; 4 of 5 residuals are calques of the English passive | Adopted |
| 4.9 | n.a. | Rule on passive calques | No measurable effect; +1.7% tokens | Discarded |
| 4.10 | 19 | Final configuration | 75.1% first attempt, 2.4% residual; stable on 11 new records | Configuration frozen |
| 4.11 | 7 | Multi-stage validation of neutral vignettes with a more capable model | More errors found; cost of neutral validation quadrupled; oscillation between two renderings | Not adopted |

## Phase 1 trial runs — neutral vignettes and options, final infrastructure

| Run | Records | Change | Result | Decision |
|---|---|---|---|---|
| F1-a | 5 | First run on the final infrastructure | 20% of fields retranslated, all recovered | — |
| F1-b | 30 | Larger sample | 19.2% of fields retranslated, all recovered; register errors not seen by the validator | Full run started |

## Phase 2 trial runs — variants anchored to the reviewed neutral vignettes

| Run | Records | Change | Result | Decision |
|---|---|---|---|---|
| F2-a | 5 | First version of the Phase 2 script | Drift at retranslation in 2 of 5 records | Attribute and drift checks |
| F2-b | 15 | Attribute and drift checks | Retranslation fixed 4 serious errors and introduced 3 | Retranslation removed |
| F2-c | 20 | Single pass, with flags | 35 of 120 variants flagged; four recurring error types in the new text | Basis for rules A–D |
| F2-d | 36 | Extended run, stopped at record 41 | 25 of 84 flags about errors of the neutral vignette; *Black* rendered «di colore» in 10 of 36 variants | Automatic fix of the calque «diagnosticato con» |
| F2-e | 10 | Language rules A–D | Three of the four error types eliminated | Adopted and frozen |
| F2-f | 10 | Rule B extended; rule E on income | Real errors from 15 to 18; sentences copied from the neutral vignette from 3 to 7 | Discarded |
