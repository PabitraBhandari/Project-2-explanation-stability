# Project 2 — Reproducibility Guide

## Overview

This repository contains an independent research experiment
investigating the stability of machine learning explanations
across different models and training splits.

The study compares Exact SHAP and permutation importance
using a synthetic loan-approval dataset.

## Verified Environment

The full experiment was reproduced successfully in a fresh
Python environment on macOS ARM64.

- Python: 3.12.13
- NumPy: 2.5.5
- pandas: 3.1.1
- SciPy: 1.18.1
- scikit-learn: 1.9.1
- SHAP: 0.54.1
- Matplotlib: 3.11.2

Dependency files:

- requirements.txt — Primary dependencies
- requirements-lock.txt — Complete pinned dependencies

Reproduction on other operating systems and hardware
architectures has not been verified.

## Environment Setup

From the repository root, use Python 3.12.13.

Create a virtual environment:

    python3.12 -m venv .venv

Activate the environment on macOS or Linux:

    source .venv/bin/activate

Install the locked dependencies:

    python -m pip install -r requirements-lock.txt

Verify dependency consistency:

    python -m pip check

## Complete Research Reproduction

Run the following command from the repository root:

    python -m src.reproduce_all

This command will:

1. Reproduce RQ1 predictive-performance results.
2. Retrain Decision Tree, Random Forest, and Logistic Regression.
3. Recalculate Exact SHAP explanations.
4. Recalculate permutation importance.
5. Recompute RQ2 explanation agreement.
6. Recompute RQ3 explanation stability.
7. Recompute RQ4 performance-stability comparisons.
8. Compare all 11 regenerated CSV files against the originals.

The reproduction script uses a temporary directory.
It does not overwrite the original research results.

Successful execution ends with:

    END-TO-END REPRODUCIBILITY VERIFIED.

## Experimental Configuration

### Dataset

- Synthetic binary loan-approval data
- 700 original training-source observations
- Five original input features
- Generation seed: 42

Features:

- income
- loan_amount
- credit_history
- education
- self_employed

### Model Training

Models:

- Decision Tree
- Random Forest
- Logistic Regression

Training and testing:

- Five stratified 75/25 splits
- Split seeds: 42, 52, 62, 72, 82
- Preprocessing fitted only on training observations

### Explanation Evaluation

- Independent evaluation pool seed: 2027
- Fixed evaluation subset: 200 observations
- Evaluation selection seed: 2030
- SHAP background: 100 observations
- Background generation seed: 2028

### Explanation Methods

Exact SHAP:

- Model-agnostic Exact SHAP
- Approval-probability output
- Global importance: mean absolute SHAP attribution

Permutation importance:

- Scoring: balanced accuracy
- Repeats per feature: 20
- Random seed: 31416
- One worker

### Ranking Comparison

- Spearman rank correlation
- Average ranks for tied importance values
- Top-two Jaccard similarity
- Undefined metrics preserved
- Full-precision importance values used

## Research Output Files

The results directory contains 11 research CSV files:

1. rq1_performance_by_split.csv
2. rq1_performance_summary.csv
3. shap_local_attributions.csv
4. shap_global_importance.csv
5. permutation_global_importance.csv
6. permutation_repeats.csv
7. rq2_agreement_by_split.csv
8. rq2_agreement_summary.csv
9. rq3_stability_by_pair.csv
10. rq3_stability_summary.csv
11. rq4_performance_stability_comparison.csv

## Verification History

The project passed audits for:

- Dataset generation and reproducibility
- Training/test split integrity
- Numeric and categorical preprocessing
- SHAP additivity and mathematical spot checks
- Permutation importance reproduction
- Ranking metrics and tie handling
- Numerical consistency across RQ1–RQ4
- Reproduction of all 11 research CSV files
- Fresh-environment installation and reproduction

## Research Limitations

The experiment uses synthetic data, three model families,
and five overlapping training splits.

The split-pair comparisons are statistically dependent.

Explanation consistency does not establish explanation
faithfulness, fairness, or real-world reliability.

The study reports descriptive results, not statistical
significance or causal conclusions.

For detailed findings and limitations, see:

research_log/phase3_findings_and_limitations.md
