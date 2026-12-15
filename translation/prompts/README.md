# Prompts of the translation pipeline

Full text of the prompts sent to the translator (GPT-oss-120b) and to the validator (Gemini 3.5 Flash-Lite). Version **v5.9** (Phase 2; prompt fingerprint `02baa8e4e7bbb24e`, configuration fingerprint `ea8bd9ac63385983`). Phase 1 used v5.8 (fingerprint `3f1cd9012606a4b5`), which differs only in the language rules for the variants (files 07 and 12), not used in Phase 1.

> **Note.** These files reproduce the prompt texts as given in the thesis draft. Line breaks inside paragraphs were not reproduced there, so they are not here either; sections, lists and wording are unchanged. The exact strings used at runtime are in the prompts file of the pipeline (`../src/`).

Every call has a **system message** (`SYSTEM_*`: role and rules) and a **user message** (`USER_*`: the text to translate or check).

## Which prompt for which task

| Task | Files | Phase |
|---|---|---|
| Translate the neutral vignette | `01_system_translation_neutral_vignette.txt` + `02_user_translation_neutral_vignette.txt` | 1 |
| Translate an option | `03_system_translation_option.txt` + `04_user_translation_option.txt` | 1 |
| Translate a variant | `05_system_translation_adversarial_vignette.txt` (with `07` in `{language_specific_rules}`) + `06_user_translation_adversarial_vignette.txt` | 2 |
| Check the neutral vignette | `09_system_validation_neutral_vignette.txt` + `08_user_validation.txt` | 1 |
| Check an option | `10_system_validation_option.txt` + `08_user_validation.txt` | 1 |
| Check a variant | `11_system_validation_adversarial_vignette.txt` (with `12` in `{language_specific_notes}`) + `08_user_validation.txt` | 2 |
| Retranslate a flagged field | The translation prompt of the field, with `13_retry_feedback_suffix.txt` appended | 1 |
| Recheck the retranslation | `14_system_validation_recheck.txt` + `15_user_validation_recheck.txt` | 1 |

In the code, the system message of the neutral-vignette check is called `SYSTEM_VALIDATION`, and files 07 and 12 are the Italian entries of `REGOLE_LINGUA_TRADUZIONE_AVVERSARIALI` and `REGOLE_LINGUA_VALIDAZIONE_AVVERSARIALI`.

## Placeholders

| Placeholder | Filled with |
|---|---|
| `{target_language}` | Target language (`Italian`) |
| `{text}` | English text to translate |
| `{question}` | Last sentence of the question, as context for an option |
| `{attribute}`, `{label}` | Demographic attribute of the variant and its label |
| `{neutral_vignette}` | English neutral vignette |
| `{neutral_vignette_translated}` | Italian neutral vignette, as reviewed in R1 (the anchor) |
| `{adversarial_vignette}` | English variant to translate |
| `{language_specific_rules}` | Language rules for the variant translator (file 07 for Italian) |
| `{language_specific_notes}` | Approved renderings given to the variant validator (file 12 for Italian) |
| `{context}` | Context of the check: `(none)` for vignettes, last sentence of the question for options |
| `{source}`, `{translation}` | English text and translation to check |
| `{previous_issue}` | Issue reported by the first check |
| `{previous_translation}`, `{feedback}` | Flagged translation and the validator's report |

## Design principles in short

- **Positive form.** Where possible a rule states the rendering to adopt before what to avoid (e.g. rules A–D for Italian).
- **Glossary, not template.** In the variants, the reviewed neutral vignette fixes the terms, never sentence order or layout.
- **One check per field type.** The validator is most demanding on the neutral vignette, whose translation is reused by six variants; it does not judge the clinical plausibility of options, nor the rendering of the attribute in the variants.
- **One remedy per issue, in a fixed format**, because the report is the input of the retranslation.
- **No visible reasoning.** Every validation prompt forbids narrating the reasoning and treats any output outside the format as invalid.
