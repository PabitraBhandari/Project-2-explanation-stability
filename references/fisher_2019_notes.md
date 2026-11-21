# Literature Note — Model Reliance and Permutation Importance

## Citation

Fisher, A., Rudin, C., & Dominici, F. (2019).
All Models are Wrong, but Many are Useful:
Learning a Variable's Importance by Studying
an Entire Class of Prediction Models Simultaneously.

Journal of Machine Learning Research, 20(177), 1-81.

Official article:
https://www.jmlr.org/papers/v20/18-760.html

## Research Problem

Different models may achieve similarly strong
predictive performance while relying on different
features.

Inspecting one fitted model may therefore give
an incomplete picture of variable importance.

## Main Contributions

1. Model Reliance (MR):
   Measures how much a fitted model relies on
   a feature using a loss-based comparison.

2. Rashomon Set:
   A defined collection of models with predictive
   loss close to a reference model.

3. Model Class Reliance (MCR):
   Measures the range of model reliance across
   models in the specified Rashomon set.

## Connection to Project 2

Our study will examine three model families:
- Decision Tree
- Random Forest
- Logistic Regression

We will evaluate them across five predefined
training and testing splits.

We will calculate permutation importance using
balanced accuracy as the scoring metric.

We will also compare permutation-importance
rankings against global SHAP rankings.

## Important Distinctions

Fisher et al. primarily define model reliance
using ratios of losses.

Our scikit-learn implementation will use the
decrease in balanced accuracy after permutation.

These quantities are related but not identical.

Our selected models and splits do not represent
the complete Rashomon set.

We will not claim to compute MCR or reproduce
the paper's theoretical guarantees.

## Methodological Limitations

- Correlated predictors can distort individual
  permutation-importance estimates.
- Results depend on the evaluation dataset.
- Results depend on the scoring metric.
- Random permutations introduce variability.
- Feature importance does not establish causality.

## Questions for Experimental Design

1. How many permutation repeats should we use?
2. How should correlated features be handled?
3. Should we use a fixed evaluation cohort?
4. How should we distinguish variation caused by
   retraining from variation caused by permutations?
5. How should we define similarly performing models?

## Status

Preliminary literature notes drafted.
Detailed critical reading and methodology review pending.
