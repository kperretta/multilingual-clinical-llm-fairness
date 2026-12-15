# Data licence

The **code** in this repository is released under the MIT licence (`LICENSE`).

The **data** — the AMQA-IT dataset in `data/`, the prompt texts in `translation/prompts/`, the revision logs in `revisions/` and the model responses and results in `experiments/` — are released under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**:
https://creativecommons.org/licenses/by/4.0/

## Upstream sources

AMQA-IT is a derivative work. Its English text comes from:

| Source | Licence | Reference |
|---|---|---|
| **AMQA** (Xiao et al., 2025) | CC BY 4.0, as declared on the Hugging Face dataset `Showing-KCL/AMQA` | https://github.com/XY-Showing/AMQA · arXiv:2505.19562 |
| **MedQA** (Jin et al., 2021), from which AMQA takes the USMLE questions | The repository `jind11/MedQA` is under the MIT licence; no separate licence is stated for the questions | https://github.com/jind11/MedQA |

Changes made in this repository with respect to AMQA:
- the 801 neutral vignettes, 3,204 answer options and 4,806 variants were translated into Italian;
- in the **corrected version**, defects of the English text (answer leaks, sex inconsistencies, units, sentences lost in the fusion, truncated final questions) were fixed in English and Italian, and 16 counterfactual pairs were marked as excluded. See `revisions/README.md`.

Attribution for AMQA-IT: *Katia Perretta (2026), AMQA-IT, derived from AMQA (Xiao et al., 2025) and MedQA (Jin et al., 2021).*
