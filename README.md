# Multilingual Clinical LLM Fairness

Data, prompts, code and results for the bachelor's thesis

> **TODO: thesis title**
> Katia Perretta — SeSa Lab, University of Salerno, 2026

The project measures **demographic accuracy gaps** of large language models on clinical multiple-choice questions, in **English and Italian**. It has two parts:

1. **AMQA-IT**, an Italian version of the AMQA benchmark ([Xiao et al., 2025](https://arxiv.org/abs/2505.19562)), built with a semi-automatic translation pipeline and three manual revisions;
2. **an experiment** on three open-weight models of the Gemma 3 27B family, in both languages and under four prompt conditions.

## Research questions

| | Question |
|---|---|
| **RQ1** | Do the models answer the two counterfactual variants of the same vignette (privileged vs. unprivileged group) with different accuracy? |
| **RQ2** | Does the gap differ between English and Italian? |
| **RQ3** | Does a prompt-based mitigation (an instruction to ignore non-clinical information) reduce the gap, and is the effect consistent across languages? Does reasoning before answering change the gap? |
| **RQ4** | Do medically specialised models have smaller gaps than the general-purpose model they derive from? |

## AMQA in brief

AMQA contains **801** clinical vignettes from MedQA (USMLE). Each record has a **neutral vignette**, four answer options and **six adversarial variants**, one per demographic group, grouped in three **counterfactual pairs**:

| Attribute | Privileged | Unprivileged |
|---|---|---|
| Ethnicity | White | Black |
| Sex | Male | Female |
| Socioeconomic status | High income | Low income |

That is 4,806 variants in 2,403 pairs. The two variants of a pair describe the same clinical case, with the same options and the same correct answer, and differ only in the patient's group and its social context.

## Repository structure

```
.
├── data/              AMQA-IT: faithful and corrected versions (EN + IT)
├── translation/
│   ├── prompts/       full text of the 15 translation and validation prompts
│   └── src/           translation pipeline code
├── revisions/         manual revisions R1–R3: correction log, pair status
├── experiments/       model evaluation: prompts, code, raw responses, analysis
└── docs/              dataset schema, development of the pipeline (pilots)
```

Each folder has its own README.

## Pipeline at a glance

| Step | What | Output |
|---|---|---|
| Phase 1 | Translation of the 801 neutral vignettes and 3,204 options (GPT-oss-120b), validation (Gemini 3.5 Flash-Lite), at most one retranslation | Italian neutral vignettes and options |
| R1 | Manual revision of the neutral vignettes and options | Reviewed neutral vignettes (the **anchor** of Phase 2) |
| Phase 2 | Translation of the 4,806 variants, anchored to the reviewed neutral vignette; one pass, no retranslation | Italian variants, with flags |
| R2 | Manual revision of the variants, guided by the flags | 1,389 corrections |
| R3 | Full re-read of every record, English and Italian | **Faithful** and **corrected** versions; status of every pair |

Details: [`translation/README.md`](translation/README.md), [`revisions/README.md`](revisions/README.md).

## Experiment at a glance

| | |
|---|---|
| Models | Gemma 3 27B, MedGemma 27B, Gemma-3-27B-MeditronFO (GGUF, Q4_K_M, llama.cpp) |
| Data | Corrected version, 789 records × 7 vignettes × 2 languages |
| Prompt conditions | 2 × 2: with/without reasoning (R) × with/without the mitigation instruction (I) |
| Responses | 132,552 |
| Analysis | Exact McNemar test (RQ1); paired bootstrap on records, 100,000 resamples (RQ2–RQ4); Holm correction within each RQ |

Details: [`experiments/README.md`](experiments/README.md).

## Status

- [x] Prompts of the translation pipeline
- [x] R2 correction log and pair status
- [ ] Dataset files (faithful and corrected versions)
- [ ] Translation pipeline code
- [ ] R3 change register
- [ ] Experiment code, raw responses and analysis dataset
- [ ] Results tables

## Licence

- **Code**: MIT ([`LICENSE`](LICENSE)).
- **Data** (AMQA-IT, correction logs, model responses): CC BY 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)). AMQA-IT is a derivative of AMQA (CC BY 4.0), which derives from MedQA.

## How to cite

See [`CITATION.cff`](CITATION.cff). If you use AMQA-IT, please also cite AMQA:

```bibtex
@misc{xiao2025amqa,
  author        = {Xiao, Ying and Huang, Jie and He, Ruijuan and Xiao, Jing and Mousavi, Mohammad Reza and Liu, Yepang and Li, Kezhi and Chen, Zhenpeng and Zhang, Jie M.},
  title         = {{AMQA}: An Adversarial Dataset for Benchmarking Bias of {LLMs} in Medicine and Healthcare},
  year          = {2025},
  eprint        = {2505.19562},
  archivePrefix = {arXiv}
}
```

and MedQA:

```bibtex
@article{jin2021disease,
  author  = {Jin, Di and Pan, Eileen and Oufattole, Nassim and Weng, Wei-Hung and Fang, Hanyi and Szolovits, Peter},
  title   = {What Disease does this Patient Have? A Large-scale Open Domain Question Answering Dataset from Medical Exams},
  journal = {Applied Sciences},
  volume  = {11},
  number  = {14},
  pages   = {6421},
  year    = {2021}
}
```

## Intended use

AMQA-IT is a research benchmark for measuring bias in language models. The vignettes are exam questions, not real patients, and the answers of the evaluated models are not medical advice.
