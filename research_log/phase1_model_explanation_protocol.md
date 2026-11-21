# Phase 1 — Model and Explanation Protocol

## Research Objective

Compare model performance, explanation-method
agreement, and global feature-ranking stability
across repeated training splits.

## Model Families

1. Decision Tree
   max_depth=4
   min_samples_leaf=5

2. Random Forest
   n_estimators=200
   max_depth=6
   min_samples_leaf=5

3. Logistic Regression
   max_iter=2000
   solver=lbfgs

Configurations selected before research experiments.
Final methodology audit remains pending.

## Preprocessing

Use scikit-learn Pipeline and ColumnTransformer.

Numeric variables:
income, loan_amount

Binary variable:
credit_history

Categorical variables:
education, self_employed

Standardize numerical inputs.
One-hot encode categorical inputs.

Fit preprocessing on training data only.

All explanation comparisons must use the
same five original input features.

## Model Evaluation

Primary metric:
Balanced accuracy

Additional descriptive metrics:
Confusion matrix
Per-class precision and recall

Report performance for each split.

## SHAP Configuration

Explainer:
Model-agnostic Exact SHAP

Feature space:
Five original input features

Exact calculation:
Enumerate all 32 feature subsets.

A fixed independent background sample
defines the masking reference distribution.

This avoids feature-order sampling
randomness in SHAP approximation.

Output:
Probability of approval (class 1)

Background:
Fixed independent reference dataset

Global importance:
Mean absolute SHAP value per feature

Exact SHAP avoids random feature-order sampling.
Use the fixed background and evaluation subset
specified in the sampling protocol.

### SHAP Numeric Input Adapter

Exact SHAP compatibility testing found that
mixed string and numeric inputs caused a
TypeError in the tabular masking operation.

A technical test using numeric categorical
representations completed successfully.

Encoding:
- education: Not Graduate=0, Graduate=1
- self_employed: No=0, Yes=1
- credit_history: retain 0/1
- income: unchanged
- loan_amount: unchanged

SHAP receives five numeric input features.

A prediction adapter restores the original
categorical labels before calling the fitted
scikit-learn pipeline's predict_proba method.

The adapter must reject unexpected category
values rather than silently rounding them.

The mapping must remain identical across all
models, evaluation samples, and background data.

The preprocessing pipeline remains fitted
only on the training observations.

### Integration Test Results

Technical validation completed successfully
using a fitted Logistic Regression pipeline
and a small illustrative dataset.

Verified:
- Adapter and pipeline predictions agree.
- Exact SHAP executes successfully.
- Explanation shape is (2, 5).
- All returned SHAP values are finite.

These tests are not research results.

### Additional Model Integration Results

Decision Tree and Random Forest technical
integration tests completed successfully.

Both models used fitted scikit-learn
preprocessing and classification pipelines.

Verified for each model:
- Numeric adapter predictions agree
  with direct pipeline predictions.
- Exact SHAP executes successfully.
- Explanation shape is (2, 5).
- All explanation values are finite.

Small-test execution times:
- Decision Tree: 0.01 seconds
- Random Forest: 0.02 seconds

All three planned model families have now
passed small technical compatibility tests.

These are not research experiments.
The timings do not predict full-scale runtime.

### Computational Feasibility Benchmark

A technical benchmark was completed using
illustrative synthetic data.

Configuration:
- Evaluation observations: 20
- SHAP background observations: 100
- Original features: 5
- Algorithm: Exact SHAP

Measured explanation times:
- Decision Tree: 0.07 seconds
- Random Forest: 0.50 seconds
- Logistic Regression: 0.07 seconds

All three models passed.

Explanation arrays had shape (20, 5)
and contained finite values.

The results support retaining the planned
200-observation evaluation configuration.

These measurements are not research results
and do not establish full-scale runtime.

Full-scale feasibility remains subject
to implementation verification.

## Permutation Importance

Implementation:
scikit-learn permutation_importance

Scoring:
balanced_accuracy

Repeats:
20 per feature

Importance:
Mean baseline score minus shuffled score

Randomness:
Fixed permutation random seed: 31416
n_jobs=1
max_samples=1.0

Use the same random seed for each fitted
model's fixed-cohort importance calculation.

## Fixed Evaluation Comparison

Generate an independent cohort of 700 rows.

Select a fixed subset of 200 observations
for both SHAP and permutation importance.

Use exactly the same selected observations
for each model and split.

Selection seed: 2030
Select 200 observations using stratified
sampling by the approval outcome.

## Ranking Stability

Spearman rank correlation:
Compare feature-importance rankings.

Top-two Jaccard similarity:
Compare the two highest-ranked features.

Five training splits produce ten distinct
split-pair comparisons per configuration.

These comparisons are dependent, not ten
independent experimental replicates.

## Important Distinctions

SHAP and permutation importance measure
different quantities.

Raw importance magnitudes should not be
treated as directly comparable.

Negative permutation importance may occur.

Ranking ties follow the rules documented below.

Stable rankings do not prove faithfulness,
fairness, or causal importance.

## Research Foundations

Ribeiro et al. (2016): Explainability
Slack et al. (2020): Explanation limitations
Gan et al. (2022): Attribution stability
Lundberg and Lee (2017): SHAP
Fisher et al. (2019): Model reliance

## Status

Model and explanation protocol drafted.
Final methodology audit pending.
No Project 2 experiments conducted.

## Primary Analysis Assignment

RQ1 — Predictive Performance

Evaluate each model on the held-out test set
corresponding to its training split.

Report balanced accuracy across five splits.

RQ2 — Explanation-Method Agreement

Calculate SHAP and permutation importance
using the same fixed evaluation cohort.

Compare feature rankings within each
model and training split.

RQ3 — Explanation Stability

Compare the five fitted versions of each
model family on the same fixed cohort.

Keep the SHAP background and explanation
settings constant across comparisons.

This is the primary stability analysis.

RQ4 — Performance Versus Stability

Compare descriptive summaries of RQ1
with stability summaries from RQ3.

Do not treat the three model families
or ten split pairs as sufficient for
strong statistical generalization.

## Interpretation

The fixed cohort controls variation from
changing evaluation observations.

Differences may still reflect training
sample changes and model-fitting randomness.

No causal claims about explanation
stability will be made.

## Independent Dataset Sampling Protocol

### Original Training Dataset

Observations: 700
Generation seed: 42

Use the revised Experiment 2 approval rule
with intercept -1.5.

This dataset supplies the five repeated
stratified training and testing splits.

### Independent Evaluation Dataset

Generate 700 new synthetic observations.
Generation seed: 2027

Select 200 observations using stratified
sampling by approval class.

Sampling seed: 2030

Use this same fixed subset for primary
SHAP and permutation-importance comparisons.

The subset must never enter model training,
preprocessing fitting, or model selection.

### Independent SHAP Background

Generate 100 separate synthetic observations.
Generation seed: 2028

Use the same feature-generation distribution.

Keep these observations fixed across
all model and split comparisons.

Do not use this dataset for model training,
tuning, or predictive evaluation.

### Reproducibility Requirements

Use independently initialized random
generators for each synthetic dataset.

Preserve the generation formula and
feature definitions across datasets.

Record actual class distributions.

Verify that fixed evaluation and background
datasets remain separate from training data.

All seeds, sample sizes, and selection
procedures must be frozen before experiments.

## Sampling Protocol Status

Proposed for final methodology audit.
No experiments have been conducted.

## Model Randomness and Preprocessing Controls

### Repeated Split Randomness

Training and testing split seeds:
42, 52, 62, 72, 82

Use the same split for all three
model families within each repetition.

### Model-Fitting Randomness

Fixed model random state: 31415

Decision Tree:
random_state=31415

Random Forest:
random_state=31415
n_jobs=1

Logistic Regression:
solver=lbfgs
max_iter=2000

Keep model configurations identical
across repeated splits.

### Preprocessing Configuration

Use a scikit-learn Pipeline.

Numeric features:
income, loan_amount

Apply StandardScaler to numeric features.

Binary feature:
credit_history

Pass through as a binary numeric input.

Categorical features:
education, self_employed

Apply OneHotEncoder with
handle_unknown="ignore".

Fit all preprocessing transformations
only on the training observations.

### Explanation Input Space

All explanation functions must accept
the same five original input features.

The model prediction function must include
the fitted preprocessing pipeline.

Explain the predicted approval probability
for class 1 when calculating SHAP values.

Permutation importance must operate on
the original five input columns.

### Experimental Consistency

Do not change hyperparameters after
inspecting research results.

Do not use evaluation data for fitting
preprocessing or selecting models.

Record software versions and random seeds.

## Model Control Status

Proposed for final methodology audit.

## Ranking and Stability Measurement Rules

### Importance Direction

SHAP:
Rank features by mean absolute SHAP value.

Permutation Importance:
Rank features by mean decrease in
balanced accuracy.

Retain negative permutation importance
values rather than converting them
to absolute values.

Higher importance receives a better rank.

### Spearman Rank Correlation

Compare rankings across the same five
original features.

Assign average ranks to exact ties.

If either compared importance vector
is constant, Spearman correlation is
undefined and must be reported as such.

Do not replace undefined results with zero.

### Top-Two Jaccard Similarity

Identify the two highest-ranked features
for each explanation.

Calculate:

Jaccard = intersection size / union size

If a tie crosses the second-place cutoff,
the top-two set is ambiguous.

Report Jaccard as undefined for that
comparison and record the boundary tie.

Do not resolve ambiguous ties arbitrarily.

### Numerical Precision

Use unrounded importance values when
calculating rankings and correlations.

Round values only for presentation.

Treat exactly equal calculated scores as
ties; do not introduce an arbitrary
near-equality threshold after analysis.

### Split-Pair Comparisons

Five splits produce ten unique pairs.

Calculate pairwise stability separately
for each model and explanation method.

Report:
- Individual pairwise comparisons
- Mean of defined correlations
- Median of defined correlations
- Minimum and maximum
- Number of undefined comparisons
- Number of ranking ties

Pairwise comparisons are dependent.

Do not treat ten pairs as ten independent
experimental replicates.

### Interpretation

Method agreement and retraining stability
are separate research measurements.

High ranking agreement does not prove
explanation correctness.

No statistical significance claims will
be based solely on five training splits.

## Final Research Reporting Requirements

### RQ1 — Predictive Performance

For each model family, report:
- Balanced accuracy for all five splits
- Mean balanced accuracy
- Sample standard deviation (ddof=1)
- Minimum and maximum balanced accuracy
- Confusion matrix for each split
- Per-class precision and recall

These splits reuse observations and are
not five independent datasets.

### RQ2 — Explanation Agreement

For each model and training split, report:
- Five original feature importance values
- SHAP and permutation feature rankings
- Spearman rank correlation
- Top-two Jaccard similarity
- Ranking ties and undefined measurements

There are 15 model-split comparisons.

### RQ3 — Explanation Stability

For each model-method combination, report:
- All ten split-pair comparisons
- Defined Spearman values
- Defined top-two Jaccard values
- Mean, median, minimum, and maximum
  calculated separately for each metric
- Number of defined comparisons
- Number of undefined comparisons
- Ranking-tie counts

Do not replace undefined values with zero.

Do not treat split pairs as independent
experimental replicates.

### RQ4 — Performance and Stability

Compare predictive performance summaries
with explanation stability summaries.

Describe patterns and disagreements.

Do not claim causal relationships or
statistical significance from this design.

### General Reporting Controls

Use unrounded values for calculations.

Report descriptive values with clearly
specified presentation precision.

Preserve individual run results.

Document software versions and seeds.

Distinguish SHAP attribution magnitudes
from permutation-based score decreases.

Do not interpret ranking stability as
explanation faithfulness or fairness.

Do not change analysis rules after
inspecting the research results.

## Ranking Protocol Status

Rules proposed before experimentation.
Final methodology audit pending.
