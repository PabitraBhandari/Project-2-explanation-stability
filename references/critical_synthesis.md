# Phase 1 — Critical Literature Synthesis

## Research Focus

How stable are global feature-importance rankings
across ML models and repeated training splits?

## Established Findings

Ribeiro et al. (2016):
Explanations can help users examine predictions
and identify problematic model behavior.

Slack et al. (2020):
Perturbation-based explanations can be manipulated.
Explanation agreement does not establish faithfulness.

Gan et al. (2022):
Attribution uncertainty and stability can be
studied quantitatively using repeated explanations.

Lundberg and Lee (2017):
SHAP provides an additive feature-attribution
framework based on Shapley values.

Fisher et al. (2019):
Well-performing models can rely differently
on the same input variables.

Lin and Wang (2025):
Investigated global SHAP ranking stability
across 100 XGBoost models using different seeds.
DOI: https://doi.org/10.3390/risks13120238

Vahedi et al. (2026):
Evaluated explainability reproducibility
using repeated retraining and ranking metrics.
DOI: https://doi.org/10.3390/app16136427

## Implications for Project 2

1. Explanation stability is an established
   research topic, not a newly discovered problem.

2. We will compare SHAP and permutation importance
   rather than assuming their scores are equivalent.

3. We will examine Decision Tree, Random Forest,
   and Logistic Regression models.

4. We will distinguish variation due to model
   retraining, evaluation data, and explainer
   randomness where the design permits.

5. Our five-split study is an exploratory,
   reproducible experiment rather than a
   comprehensive statistical benchmark.

## Proposed Independent Contribution

A controlled comparison of global explanation
method agreement and feature-ranking stability
across three classical ML model families and
repeated stratified splits of a synthetic dataset.

## Limitations

- Synthetic data restricts generalizability.
- Five splits provide limited statistical evidence.
- Stable rankings do not establish faithfulness.
- Feature importance does not establish causality.
- No claim of new algorithm development.
- Research novelty has not been established.

## Questions to Resolve

- Fixed versus changing evaluation observations
- SHAP background dataset and output definition
- Number of permutation repeats
- Feature-ranking ties
- Summary statistics for repeated comparisons

## Status

Critical literature synthesis — preliminary.
Experimental methodology not yet finalized.
