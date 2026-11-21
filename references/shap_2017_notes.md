# Literature Note — SHAP

## Citation
Lundberg, S. M., & Lee, S.-I. (2017).
A Unified Approach to Interpreting Model Predictions.
Advances in Neural Information Processing Systems 30.

Official paper:
https://arxiv.org/abs/1705.07874

## Research Problem
Different explanation methods lack a unified
theoretical framework for attributing predictions
to individual features.

## Main Contribution
SHAP uses Shapley values from cooperative game
theory to attribute a model's prediction to features.

## Important Properties
1. Local accuracy
2. Missingness
3. Consistency

## Connection to Project 2
We will use SHAP to generate feature attributions
for Decision Tree, Random Forest, and Logistic
Regression models.

For each fitted model, we plan to compute global
importance by averaging the absolute SHAP values
for each original input feature.

We will compare those rankings with permutation
importance and evaluate variation across splits.

## Methodological Considerations
- Use consistent feature definitions.
- Specify the prediction output being explained.
- Document the SHAP background dataset.
- Distinguish local attribution from global importance.
- Do not confuse SHAP consistency with retraining stability.
- Do not claim that stable SHAP rankings prove faithfulness.

## Research Status
Preliminary literature notes drafted.
Background selection and attribution settings
remain to be finalized.
