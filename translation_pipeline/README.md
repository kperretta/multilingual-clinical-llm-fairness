# Translation Pipeline

To enable multilingual evaluation, the original AMQA benchmark (English) is translated into **Italian** and **Spanish** through a semi-automatic translation pipeline designed to preserve the original clinical meaning.

This module contains the code used to generate the multilingual versions of the AMQA benchmark.

## Objective

The goal of the translation pipeline is to produce **Italian** and **Spanish** versions of the original English benchmark while preserving:

* clinical meaning;
* multiple-choice structure;
* answer correctness;
* demographic information;
* metadata consistency.

## Pipeline
The pipeline consists of the following steps:

1. **Automatic Translation**

   * Clinical questions are translated using state-of-the-art LLMs.

2. **Quality Verification**

   * Translations are reviewed to ensure semantic equivalence with the original questions.
   * Clinical terminology, answer choices, and demographic descriptors are preserved.

3. **Formatting Validation**

   * Multiple-choice structure and metadata are maintained.
   * No modifications are introduced to the underlying clinical content.

The resulting multilingual datasets allow direct comparison of model performance across languages while controlling for differences in clinical information.

## Output

The pipeline produces language-specific datasets that can be directly used by the experimental framework for multilingual fairness evaluation.

## Directory Structure

```text
translation_pipeline/
├── scripts/
├── prompts/
├── reports/
└── README.md
```


