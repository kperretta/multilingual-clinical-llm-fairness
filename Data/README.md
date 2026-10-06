# Data

This directory contains the datasets used throughout the project, including the original benchmark and its multilingual translations.

## Contents

* **Original benchmark**: English version of the AMQA dataset.
* **Translated benchmarks**: Italian version generated through the translation pipeline.

## Dataset Organization

```text id="jv5x4l"
data/
├── original/
│   └── amqa_en.jsonl
├── translated/
    ├── amqa_it_fase1.jsonl
    ├── amqa_it_fase1_revisioned.jsonl
    └── amqa_it.jsonl
```

## Purpose

The datasets in this directory are used to:

* evaluate demographic bias in clinical LLMs;
* compare model performance across English and Italian;
* assess the effectiveness of prompt-based bias mitigation strategies.

## Notes

The translated datasets preserve the original clinical content while adapting the language to enable fair multilingual evaluation. All versions maintain the same question identifiers, answer options, and demographic annotations to ensure direct comparability across languages.
