# Phase 1 — Research Hypotheses

## Research Objective

Investigate predictive performance, explanation-method
agreement, and feature-ranking stability across
different models and repeated training splits.

## H1 — Predictive Performance

Prediction:
Balanced accuracy will vary across model families
and repeated training splits.

Measurement:
Balanced accuracy, mean, standard deviation,
and range for each model.

## H2 — Explanation Agreement

Prediction:
Agreement between SHAP and permutation importance
will differ across model families.

Measurement:
Spearman rank correlation and top-two Jaccard
similarity within each model and split.

## H3 — Explanation Stability

Prediction:
At least one model-method combination will exhibit
changes in feature rankings across training splits.

Measurement:
Pairwise ranking comparisons across five splits,
using Spearman correlation and Jaccard similarity.

The ten split-pair comparisons per combination
are not independent experimental replicates.

## H4 — Performance Versus Stability

Status: Exploratory.

Prediction:
Model rankings by average balanced accuracy
will not always match model rankings by
explanation stability.

Measurement:
Descriptive comparison across model families.

## Experimental Design

Models:
- Decision Tree
- Random Forest
- Logistic Regression

Explanation Methods:
- SHAP
- Permutation Importance

Random Seeds:
42, 52, 62, 72, 82

Dataset:
Controlled synthetic loan-approval dataset
derived from Project 1.

## Methodological Requirements

- Use consistent training splits across models.
- Prevent data leakage during preprocessing.
- Define SHAP background observations.
- Control explanation randomness.
- Compare the same five original features.
- Define a ranking-tie policy.
- Specify evaluation observations before testing.

## Research Limitations

- Synthetic data limits generalization.
- Five splits provide limited statistical evidence.
- Stability does not establish faithfulness.
- Importance does not establish causality.
- No experimental results have been produced.

## Status

Hypotheses drafted before experimentation.
Experimental protocol drafted.
Final methodology audit pending.
