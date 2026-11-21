# Phase 1 — Research Problem and Questions

## Working Title

How Stable Are Machine Learning Explanations
Across Different Models and Data Splits?

## Research Area

Trustworthy AI, Explainable AI,
Model Reliability, Explanation Stability

## Research Problem

Machine learning models can achieve similar predictive
performance while producing different explanations.

This study will examine the consistency of global
feature-importance rankings across different
classification models and repeated data splits.

## Research Questions

RQ1:
How does predictive performance vary across
Decision Tree, Random Forest, and Logistic Regression?

RQ2:
How strongly do SHAP and permutation importance
agree on feature-importance rankings?

RQ3:
How stable are the rankings across repeated
stratified train/test splits?

RQ4:
Is predictive performance associated with
explanation-ranking stability?

## Literature Foundations

Ribeiro et al. (2016):
Importance of understanding model predictions.

Slack et al. (2020):
Limitations and vulnerabilities of explanations.

Gan et al. (2022):
Motivation for measuring explanation stability
and attribution uncertainty.

## Research Boundaries

- Controlled synthetic dataset only.
- No claims about real lending decisions.
- No claims that stability proves explanation faithfulness.
- No claims that feature importance proves fairness.
- No claim of research novelty before reviewing
  directly related prior work.
- No experimental findings yet.

## Methodology Questions to Resolve

1. How should explanations be compared across models?
2. How do we distinguish training-split variability
   from evaluation-sample variability?
3. How should SHAP background data be selected?
4. How should ranking ties be handled?
5. What conclusions are justified with five splits?

## Status

Phase 1 — Research problem drafted.
Literature review and methodology not yet finalized.

## Operational Definitions — Initial Draft

Predictive performance:
Measured primarily using balanced accuracy on
held-out evaluation data.

Explanation-method agreement:
Similarity between global SHAP and permutation
importance feature rankings for a trained model.

Explanation stability:
Consistency of feature-importance rankings across
repeated training and data-splitting experiments.

Ranking correlation:
Spearman rank correlation will quantify agreement
in the ordering of the five original features.

Top-feature overlap:
Jaccard similarity will compare the two highest-ranked
features between explanations.

Evaluation controls:
The experimental protocol will specify evaluation
cohorts, SHAP background samples, random seeds,
feature representation, and ranking tie handling.

Interpretation:
Explanation stability does not establish explanation
faithfulness, causal importance, or model fairness.

Research status:
Operational definitions have been documented
and reviewed against the relevant literature.
Final methodology approval remains pending.
