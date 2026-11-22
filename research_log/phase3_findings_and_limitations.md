# Project 2: Verified Findings and Limitations

## Research title

How Stable Are Machine Learning Explanations Across
Different Models and Data Splits?

## Status

RQ1-RQ4 computational analyses completed.

Numerical claims independently checked during Phase 3,
Audit 4B.

This document records descriptive findings from the
predefined experimental setup. It does not establish
statistical significance or general causal relationships.

## Experimental context

The study uses a synthetic binary loan-approval dataset
with five original input features:

- income
- loan_amount
- credit_history
- education
- self_employed

Three model families were evaluated:

- Decision Tree
- Random Forest
- Logistic Regression

Each model used five predefined stratified training/test
splits with seeds 42, 52, 62, 72, and 82.

RQ1 evaluates predictive performance on each split's
held-out test observations.

RQ2 and RQ3 use global explanations calculated on a
separate fixed cohort of 200 synthetic observations.

Exact SHAP uses a fixed 100-observation background and
explains approval probabilities.

Permutation importance uses balanced accuracy with
20 repeats per feature.

## RQ1: Predictive performance

Mean balanced accuracy across five splits:

| Model | Mean balanced accuracy |
|---|---:|
| Decision Tree | 0.759664 |
| Random Forest | 0.751996 |
| Logistic Regression | 0.755987 |

Decision Tree had the highest observed mean balanced
accuracy.

The difference between the highest and lowest model
means was approximately 0.007668.

The observed performance differences were small.
The study does not establish that any model family is
generally superior.

## RQ2: Agreement between explanation methods

Mean Spearman correlation across five splits:

| Model | Mean Spearman | Mean top-two Jaccard |
|---|---:|---:|
| Decision Tree | 0.934936 | 1.000000 |
| Random Forest | 0.960000 | 1.000000 |
| Logistic Regression | 0.940000 | 0.866667 |

Both explanation methods showed high positive
feature-ranking agreement in this experimental setup.

Decision Tree and Random Forest had identical top-two
feature sets between methods in all five splits.

Logistic Regression showed some disagreement in its
top-two feature sets.

Agreement does not establish explanation faithfulness
or correctness.

## RQ3: Stability across training splits

Mean pairwise Spearman correlation across ten split pairs
per model and explanation method:

| Model | Method | Mean Spearman | Mean top-two Jaccard |
|---|---|---:|---:|
| Decision Tree | Exact SHAP | 0.960000 | 1.000000 |
| Decision Tree | Permutation | 0.884482 | 1.000000 |
| Random Forest | Exact SHAP | 1.000000 | 1.000000 |
| Random Forest | Permutation | 0.940000 | 1.000000 |
| Logistic Regression | Exact SHAP | 0.960000 | 0.733333 |
| Logistic Regression | Permutation | 0.880000 | 0.600000 |

Random Forest had the highest observed mean Spearman
stability for both explanation methods.

Random Forest's Exact SHAP rankings were identical
across all five training splits.

Exact SHAP produced higher mean Spearman stability
than permutation importance for all three models.

Logistic Regression showed greater variation in its
top-two feature sets than the other tested models.

These findings describe the tested configurations only.

## RQ4: Performance versus explanation stability

Decision Tree had the highest mean predictive
performance, while Random Forest had the highest
mean explanation stability.

Therefore, the highest observed mean balanced accuracy
did not coincide with the highest observed mean
explanation stability.

This is a descriptive comparison across three model
families, not evidence of a general statistical
relationship or causal effect.

## Interpretation boundaries

1. The dataset is synthetic. Results do not establish
   behavior on real-world lending records.

2. Only three model families and five training splits
   were investigated.

3. Training splits overlap. The ten split-pair
   comparisons within each model and method are
   statistically dependent.

4. The evaluation cohort and SHAP background were
   held fixed. Their variability was not studied.

5. Ranking stability measures consistency, not
   faithfulness, fairness, robustness to distribution
   shift, or the correctness of individual explanations.

6. SHAP and permutation importance measure different
   properties of model behavior. Their raw importance
   magnitudes are not directly compared.

7. The synthetic data-generating rules and selected
   hyperparameters may influence the observed rankings.

8. These analyses do not establish statistical
   significance or general model superiority.

9. RQ1 performance uses split-specific held-out test
   observations; explanation analyses use a separate
   fixed evaluation cohort. Their reported scores
   represent different measurements.

## Verification record

Phase 3 audits completed so far:

- Audit 1: Dataset reproducibility and split integrity
- Audit 2: Numeric preprocessing and training integrity
- Audit 3: Explanation consistency and independent
  mathematical spot checks
- Audit 4A: Independent reproduction of all 75 RQ2
  and RQ3 ranking comparisons
- Audit 4B: Numerical verification of central findings

Subsequent Phase 3 work completed end-to-end reproduction. All 11 research CSV files were reproduced successfully in a fresh Python 3.12.13 environment on macOS ARM64. The source-code methodology review was completed later during Phase 4C. Cross-platform reproduction has not been verified.

## Primary result files

- results/rq1_performance_summary.csv
- results/rq2_agreement_summary.csv
- results/rq3_stability_summary.csv
- results/rq4_performance_stability_comparison.csv

This document is an internal research findings record,
not a peer-reviewed publication.
