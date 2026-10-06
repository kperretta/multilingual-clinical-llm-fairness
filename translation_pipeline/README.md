# Translation Pipeline

To enable multilingual evaluation, the original AMQA benchmark (English) is translated into **Italian** through a semi-automatic translation pipeline designed to preserve the original clinical meaning.

This module contains the code used to generate the multilingual versions of the AMQA benchmark.

## Objective

The goal of the translation pipeline is to produce an **Italian version** of the original English benchmark while preserving:

* clinical meaning;
* multiple-choice structure;
* answer correctness;
* demographic information;
* metadata consistency.

## Pipeline
The pipeline consists of the following steps:

1. **Automatic Translation and Quality Verification of the neutrals**

   * Clinical questions are translated and revisioned using state-of-the-art LLMs.
   * Translations are reviewed to ensure semantic equivalence with the original questions.
   * Clinical terminology, answer choices, and demographic descriptors are preserved.

2.  **Manual Quality Verification of the neutrals**
   
3.  **Automatic Transalationand Quality Verification of the biased variants**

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


