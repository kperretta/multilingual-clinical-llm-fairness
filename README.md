# Multilingual Clinical LLM Fairness

Evaluation of demographic bias and prompt-based mitigation strategies in Large Language Models for clinical question answering.

## Overview

This repository contains the code developed for my internship/thesis project on **fairness in Large Language Models (LLMs)** applied to **clinical decision support**.

The project investigates whether LLMs exhibit demographic bias when answering medical multiple-choice questions, whether this behavior changes across different languages, and whether prompt-based mitigation techniques can reduce performance disparities among demographic groups.

## Research Objectives

The project aims to:

* Measure demographic bias in clinical question answering.
* Compare fairness across **English**, **Italian**, and **Spanish**.
* Evaluate prompt-based bias mitigation techniques.
* Analyze whether mitigation effectiveness is consistent across languages.

## Methodology

The experimental framework combines ideas from two recent works:

* **AMQA (Xiao et al., 2025)** as the benchmark for demographic bias evaluation.
* **Bias Mitigation in RAG Medical QA (Ji et al., 2025)** for prompt-based mitigation strategies.

The benchmark consists of demographic variants of USMLE clinical questions where only patient demographic information changes while the medical content remains identical.

## Experimental Pipeline

1. **Baseline Evaluation**

   * Evaluate multiple LLMs on the complete AMQA benchmark.
   * Compare demographic performance gaps.
   * Perform experiments in English, Italian, and Spanish.

2. **Prompt-based Mitigation**

   * Apply mitigation techniques to a representative subset of the benchmark.
   * Compare fairness metrics before and after mitigation.

3. **Multilingual Analysis**

   * Replicate the entire pipeline across all three languages.
   * Compare language-dependent effects.

## Evaluation

The experiments measure:

* Clinical accuracy
* Demographic performance gaps
* Fairness metrics
* Impact of prompt-based mitigation
* Cross-language comparison

## References

* Xiao et al. (2025). *Adversarial Medical Question Answering (AMQA).*
* Ji et al. (2025). *Bias Mitigation in RAG Medical Question Answering.*

## Disclaimer

This repository is intended exclusively for research purposes. The evaluated models are **not** intended for clinical use or medical decision making.
