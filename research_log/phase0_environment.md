# Phase 0 — Research Environment Verification

## Project
How Stable Are Machine Learning Explanations
Across Different Models and Data Splits?

## Research Purpose
Independent Explainable AI research portfolio
for Fall 2027 Computer Science PhD applications.

## System
Architecture: Apple Silicon arm64
Python: 3.12.13
Environment: .venv

## Primary Dependencies
numpy: 2.5.5
pandas: 3.1.1
scipy: 1.18.1
scikit-learn: 1.9.1
shap: 0.54.1
matplotlib: 3.11.2
jupyterlab: 4.6.6
ipykernel: 7.4.0

Full dependencies: requirements-lock.txt

## Completed Verification
- Python virtual environment activated.
- Python executable points inside .venv.
- pip dependency consistency check passed.
- Scientific libraries imported successfully.
- Logistic Regression training passed.
- Balanced accuracy evaluation passed.
- Permutation importance calculation passed.
- Model-agnostic SHAP calculation passed.

## Smoke-Test Details
Dataset: Synthetic, 120 observations, 5 features
Model: Logistic Regression
Training/testing: Stratified 75/25 split
Random seed: 42
Balanced accuracy: 0.900

The smoke-test score is not a research result.

## Literature Foundations
1. Ribeiro et al. (2016), ACM KDD
2. Slack et al. (2020), ACM AIES
3. Gan et al. (2022), ACM CCS

See references/README.md for full citations.

## Reproducibility Notes
The research will document dataset generation,
random seeds, preprocessing, model configuration,
feature attribution, and evaluation procedures.

## Jupyter Verification
- JupyterLab 4.6.6 verified.
- Python 3 kernel located inside the project virtual environment.
- Machine learning and explanation smoke tests passed.

## Phase 0 Status
Environment setup and technical verification completed.
Formal research experiments have not started.
