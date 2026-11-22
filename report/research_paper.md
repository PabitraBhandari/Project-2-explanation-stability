# How Stable Are Machine Learning Explanations Across Different Models and Data Splits?

*Independent Research Paper: Working Draft*

## Abstract

Machine learning explanations can help researchers inspect model predictions, but the consistency of those explanations across model retraining remains an important evaluation concern. This study investigates predictive performance, explanation-method agreement, and global feature-ranking stability across three machine learning models: Decision Tree, Random Forest, and Logistic Regression. Using 700 synthetic loan-approval observations, five predefined stratified training splits, and a fixed independent evaluation cohort of 200 observations, we compare model-agnostic Exact SHAP with permutation importance. We measure ranking agreement and stability using Spearman rank correlation and top-two Jaccard similarity.

The three models achieved similar mean held-out balanced accuracy, ranging from 0.7520 to 0.7597. The two methods showed high ranking agreement and selected identical top-two features in 14 of the 15 model-split comparisons. For retraining stability, Random Forest achieved the highest mean pairwise Spearman correlation under both methods: 1.0000 for Exact SHAP and 0.9400 for permutation importance. Decision Tree achieved the highest mean predictive performance, demonstrating that the highest observed accuracy did not coincide with the highest observed explanation stability.

These findings describe a controlled synthetic-data experiment rather than establishing general model superiority or explanation correctness. The study provides a reproducible exploratory comparison of global explanation rankings under repeated model training.

**Keywords:** Explainable Artificial Intelligence, SHAP, Permutation Importance, Explanation Stability, Machine Learning, Feature Attribution, Reproducibility

## 1. Introduction

Machine learning models increasingly support predictions in domains where understanding model behavior is important. In applications such as lending, researchers and practitioners may wish to know which features contribute to a model's predictions and whether the resulting explanations remain consistent when the model is retrained.

Explainable artificial intelligence (XAI) methods provide tools for examining model predictions. Ribeiro et al. [1] introduced LIME as a method for approximating individual predictions using interpretable local models. Lundberg and Lee [2] introduced SHAP, a feature-attribution framework based on Shapley values. Both approaches demonstrate how explanations can supplement conventional predictive evaluation.

However, generating an explanation does not automatically establish that the explanation is reliable. Previous research has demonstrated vulnerabilities in post-hoc explanation methods [4] and investigated the variability of feature attributions under different experimental conditions [5].

A separate concern is the stability of explanations across repeated model training. Training a model using different subsets of the same data can change its learned relationships. Even when predictive performance remains similar, global feature-importance rankings may differ. Such differences matter when explanations are used to describe which factors a model considers most influential.

Prior work has examined variable reliance across well-performing models [3] and studied the stability of global SHAP rankings under changes in model training [6, 7]. These studies support the importance of evaluating explanation consistency rather than treating a single fitted model's explanation as definitive.

This project investigates that issue through a controlled experiment involving three classical machine learning model families and two explanation approaches. We train each model on five predefined stratified splits of a synthetic loan-approval dataset. We then calculate global feature importance using Exact SHAP and permutation importance on a fixed independent evaluation cohort.

The study focuses on four measurements: held-out predictive performance, agreement between explanation methods, stability across retrained models, and the descriptive relationship between performance and stability.

The principal contribution is a reproducible experimental comparison that applies consistent feature definitions, evaluation observations, and ranking metrics across model families. The project does not introduce a new explanation algorithm or establish a novel theoretical result.

## 2. Related Work

### 2.1 Foundations of Explainable Artificial Intelligence

Ribeiro et al. [1] introduced LIME, which explains individual model predictions through interpretable local approximations. The work highlights the importance of investigating model behavior rather than relying exclusively on predictive scores.

Lundberg and Lee [2] developed SHAP, a unified framework for assigning feature contributions to individual predictions. SHAP draws on cooperative game theory and describes desirable properties of additive feature-attribution explanations.

In this study, we use model-agnostic Exact SHAP to calculate feature contributions for predicted approval probabilities. We summarize local explanations into global importance rankings by averaging absolute attribution values across a fixed evaluation cohort.

### 2.2 Permutation Importance and Model Reliance

Fisher, Rudin, and Dominici [3] examined variable importance through model reliance and model class reliance. Their framework emphasizes that models with similar predictive performance may depend differently on individual variables.

Our study uses scikit-learn permutation importance, measuring the decrease in balanced accuracy when the values of an original input feature are shuffled.

This differs from Fisher et al.'s model reliance formulation, which uses loss-based ratios. We do not estimate model class reliance or construct a Rashomon set.

Because SHAP and permutation importance quantify different aspects of model behavior, we compare their feature rankings instead of treating their raw importance magnitudes as equivalent.

### 2.3 Explanation Reliability and Robustness

Slack et al. [4] demonstrated that post-hoc explanation methods can be vulnerable to adversarial manipulation. Their results illustrate why apparently plausible feature attributions should not automatically be treated as faithful descriptions of model behavior.

Gan et al. [5] introduced MeTFA to quantify attribution uncertainty and improve explanation stability under perturbations. Their work addresses a different stability setting from our comparison of models trained on different data splits.

Our experiment addresses a narrower question: whether global importance rankings remain consistent when models are retrained on different data splits. We do not implement MeTFA, perform adversarial attacks, or evaluate explanation faithfulness directly.

### 2.4 Explanation Stability Under Repeated Training

Lin and Wang [6] investigated global SHAP ranking stability in credit-risk modeling by examining 100 XGBoost models trained with different random seeds. Their work evaluates variability associated with model initialization, while our study changes the training-data splits.

Vahedi et al. [7] studied explainability reproducibility and decision stability using repeated retraining and diagnostic measures. Their work further illustrates the importance of examining explanation behavior alongside predictive performance.

These studies establish that explanation stability is an existing research area. Our experiment complements this literature through a smaller, controlled comparison of Decision Tree, Random Forest, and Logistic Regression models, using both Exact SHAP and permutation importance.

In the cited recent credit-risk studies, the explanation-stability analyses focus on XGBoost and SHAP. Our experiment compares three model families and two explanation methods within the same predefined protocol.

## 3. Research Questions

**RQ1: Predictive Performance:** How does held-out balanced accuracy vary across Decision Tree, Random Forest, and Logistic Regression models trained on five stratified data splits?

**RQ2: Explanation Agreement:** To what extent do Exact SHAP and permutation importance agree on global feature-importance rankings for the same fitted model?

**RQ3: Explanation Stability:** How consistent are the global importance rankings of each explanation method across models retrained using different data splits?

**RQ4: Performance Versus Stability:** Does the ordering of observed mean predictive performance correspond to the ordering of observed mean explanation stability across the three model families?

The investigation is exploratory. Results are interpreted descriptively, without treating overlapping split-pair comparisons as independent statistical replicates.

## 4. Experimental Methodology

### 4.1 Study Design

This study uses a controlled, reproducible experimental
design to investigate predictive performance, explanation
agreement, and global feature-ranking stability.

Three classification model families are evaluated across
five predefined stratified training/test splits.

For each trained model, we compute global feature
importance using two explanation methods: model-agnostic
Exact SHAP and permutation importance.

We compare their feature rankings within each fitted
model and assess ranking consistency across retraining.

The experiments are exploratory. We report descriptive
statistics rather than formal hypothesis tests.

### 4.2 Synthetic Dataset

The experiments use a programmatically generated
synthetic binary loan-approval dataset containing
700 observations.

The input features are:

- income
- loan_amount
- credit_history
- education
- self_employed

The target represents a synthetic loan-approval outcome.

The data generator uses the following scoring rule:

    score = -1.5
          + 1.2 * I(credit_history = 1)
          + 0.8 * I(income > 45000)
          + 0.6 * I(loan_amount < 35000)
          + 0.2 * I(education = Graduate)
          - 0.3 * I(self_employed = Yes)
          + noise

Here, I denotes an indicator function, and noise
is sampled from a normal distribution with mean
zero and standard deviation 0.55.

The generator transforms this score using the
logistic function and assigns approval class 1
when the resulting probability exceeds 0.5.

The outcomes are thresholded rather than sampled
from a Bernoulli distribution.

We use generation seed 42 for the original dataset.
All experiments operate on the same predefined
feature definitions and synthetic generation procedure.

Because the data are synthetic, the results cannot be
assumed to represent real lending decisions.

### 4.3 Training and Testing Protocol

We create five stratified training/test splits using
random seeds 42, 52, 62, 72, and 82.

Each split assigns 75% of observations to training
and 25% to testing, yielding 525 training observations
and 175 held-out test observations.

All three model families use the same splits.

The models are:

**Decision Tree**
- Maximum depth: 4
- Minimum samples per leaf: 5

**Random Forest**
- Number of trees: 200
- Maximum depth: 6
- Minimum samples per leaf: 5
- Parallel jobs: 1

**Logistic Regression**
- Solver: lbfgs
- Maximum iterations: 2000

Decision Tree and Random Forest use a fixed model
random state of 31415.

Model configurations remain unchanged across splits.

We fit preprocessing transformations exclusively on
training observations using scikit-learn pipelines.

Numerical features income and loan_amount are
standardized using StandardScaler.

The binary credit_history feature passes through
without scaling.

Categorical features education and self_employed
are encoded using OneHotEncoder with
handle_unknown="ignore".

Preprocessing and prediction are performed through
the fitted pipeline.

### 4.4 Predictive Performance (RQ1)

We evaluate each fitted model on its corresponding
held-out test observations.

Our primary predictive metric is balanced accuracy,
which averages recall across the two outcome classes.

For each model, we summarize the five split-level
balanced-accuracy scores using the mean and sample
standard deviation.

The training splits overlap, so their performance
measurements are not treated as results from five
independent datasets.

### 4.5 Independent Explanation Evaluation

We use an evaluation cohort separate from the
original training/testing dataset.

An independent synthetic pool of 700 observations
is generated using seed 2027.

A stratified sample of 200 observations is selected
from this pool using seed 2030.

The same 200 observations are used for every
model, training split, and explanation method.

These observations do not enter model training,
preprocessing fitting, or model selection.

For Exact SHAP, we generate a separate fixed
background dataset of 100 observations using
seed 2028.

The background remains unchanged across all
model and split comparisons.

Fixing the evaluation cohort and background controls
these sources of variation but does not establish
stability under alternative evaluation populations.

### 4.6 Model-Agnostic Exact SHAP

We compute Exact SHAP explanations over the five
original input features.

The explained model output is the predicted
probability of loan approval (class 1).

A numeric input adapter represents categorical
features numerically for SHAP calculations and
restores their original categories before passing
observations to the fitted prediction pipeline.

The adapter preserves the original feature definitions.

With five features, the exact calculation can account
for all 32 feature subsets under the specified masking
and background configuration.

For each fitted model, we calculate local SHAP
attributions on the fixed 200-observation cohort.

We then obtain global importance by taking the
mean absolute SHAP attribution for each original
feature across these observations.

Higher global importance receives a better
feature-ranking position.

### 4.7 Permutation Importance

We calculate permutation importance using
scikit-learn's permutation_importance implementation
on the same fixed evaluation cohort.

The scoring metric is balanced accuracy.

Each original feature is permuted 20 times using
fixed random seed 31416 and one worker.

Importance is calculated as the baseline
balanced-accuracy score minus the score after
permuting that feature.

We use the mean importance across the 20 repeats
to rank features.

Negative importance values are retained rather
than converted to absolute values.

Permutation importance and SHAP measure different
quantities. We therefore compare their rankings,
not their raw importance magnitudes.

### 4.8 Explanation Agreement (RQ2)

For each fitted model and training split, we compare
the five-feature global ranking produced by Exact
SHAP with the ranking produced by permutation
importance.

There are 15 such model-split comparisons.

We use two agreement metrics:

**Spearman rank correlation:** Measures the
association between the two complete feature rankings.

**Top-two Jaccard similarity:** Measures the overlap
between the sets of the two highest-ranked features.

We report split-level scores and descriptive
summaries separately for each model.

### 4.9 Explanation Stability (RQ3)

We assess whether global feature rankings remain
consistent across the five training splits.

For every model family and explanation method,
we compare all ten distinct pairs of fitted models.

This yields six model-method combinations and
60 split-pair comparisons in total.

We calculate Spearman rank correlation and
top-two Jaccard similarity for every pair.

For each combination, we report the mean, median,
minimum, and maximum of defined comparisons.

All ten comparisons within a combination are
dependent because they share the same five fitted
model instances.

We do not interpret them as ten independent
experimental replicates.

### 4.10 Ranking Ties and Undefined Metrics

We calculate rankings from full-precision
feature-importance values.

Exact ties receive average ranks when calculating
Spearman correlation.

If either compared importance vector is constant,
Spearman correlation is undefined.

If a ranking tie crosses the second-place cutoff,
the corresponding top-two Jaccard comparison is
considered undefined.

Undefined metrics are recorded rather than
replaced by zero.

The verified experiment produced defined values
for all 15 RQ2 and all 60 RQ3 comparisons.

### 4.11 Performance and Stability (RQ4)

We compare each model family's mean held-out
balanced accuracy with its mean Spearman ranking
stability under each explanation method.

Performance scores come from split-specific
held-out test sets, whereas explanation stability
comes from the separate fixed evaluation cohort.

The comparison is descriptive.

We do not fit a regression model, perform
significance tests, or infer a causal relationship
between predictive performance and explanation
stability.

### 4.12 Computational Reproducibility

All experiments use fixed seeds and pinned
Python dependencies.

The research was successfully regenerated and
verified in a fresh Python 3.12.13 environment
on macOS ARM64.

The command:

    python -m src.reproduce_all

regenerates the research outputs in a temporary
directory and compares all 11 resulting CSV files
against their saved versions.

This test preserves the original result files.

Cross-platform reproduction has not been established.

Detailed reproduction instructions are available
in REPRODUCIBILITY.md.

## 5. Experimental Results

This section presents the verified descriptive results
for RQ1 through RQ4. All reported statistics derive
from the saved experimental CSV files.

### 5.1 RQ1: Predictive Performance

Table 1 presents balanced accuracy for each model
on the five predefined held-out test splits.

**Table 1. Balanced accuracy by training split.**

| Split seed | Decision Tree | Random Forest | Logistic Regression |
| --- | --- | --- | --- |
| 42 | 0.7957 | 0.7537 | 0.7574 |
| 52 | 0.7731 | 0.7768 | 0.7631 |
| 62 | 0.7206 | 0.7532 | 0.7710 |
| 72 | 0.7857 | 0.7679 | 0.7715 |
| 82 | 0.7232 | 0.7085 | 0.7169 |

Table 2 summarizes mean performance, sample standard
deviation, and observed minimum and maximum.

**Table 2. Predictive performance summary.**

| Model | Mean | Sample SD | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| Decision Tree | 0.759664 | 0.035401 | 0.720588 | 0.795693 |
| Random Forest | 0.751996 | 0.026275 | 0.708508 | 0.776786 |
| Logistic Regression | 0.755987 | 0.022622 | 0.716912 | 0.771534 |

Decision Tree achieved the highest observed mean
balanced accuracy. Logistic Regression ranked second,
followed by Random Forest.

The difference between the largest and smallest
model means was 0.007668.

These differences were small and should not be
interpreted as evidence of general model superiority.

![Figure 1: Predictive performance across five splits](../figures/rq1_predictive_performance.png)

**Figure 1.** Held-out balanced accuracy across five
stratified training splits. Individual observations
are displayed alongside means and sample standard
deviations. The vertical axis is cropped for detail.

### 5.2 RQ2: Agreement Between Explanation Methods

Table 3 summarizes within-model agreement between
Exact SHAP and permutation-importance rankings.

**Table 3. Explanation-method ranking agreement.**

| Model | Mean Spearman | Mean top-two Jaccard |
| --- | --- | --- |
| Decision Tree | 0.934936 | 1.000000 |
| Random Forest | 0.960000 | 1.000000 |
| Logistic Regression | 0.940000 | 0.866667 |

Across the three model families, mean Spearman
correlations ranged from approximately 0.935 to 0.960.

Decision Tree and Random Forest had identical top-two
feature sets between explanation methods across
all five training splits.

For Logistic Regression, four of the five splits
had perfect top-two Jaccard agreement. One split
had a Jaccard value of approximately 0.333.

Thus, 14 of the 15 model-split comparisons produced
identical top-two feature sets across methods.

High ranking agreement describes consistency
between methods. It does not demonstrate that
either method is faithful or correct.

![Figure 2: Agreement between Exact SHAP and permutation importance](../figures/rq2_explanation_agreement.png)

**Figure 2.** Within-model explanation agreement
using Spearman rank correlation and top-two Jaccard
similarity across five training splits per model.
The individual split results and observed ranges
are shown alongside their means.

### 5.3 RQ3: Explanation Stability Across Training Splits

Table 4 summarizes explanation stability across
ten distinct split pairs for each model-method
combination.

**Table 4. Mean pairwise explanation stability.**

| Model | Method | Mean Spearman | Mean top-two Jaccard |
| --- | --- | --- | --- |
| Decision Tree | Exact SHAP | 0.960000 | 1.000000 |
| Decision Tree | Permutation importance | 0.884482 | 1.000000 |
| Random Forest | Exact SHAP | 1.000000 | 1.000000 |
| Random Forest | Permutation importance | 0.940000 | 1.000000 |
| Logistic Regression | Exact SHAP | 0.960000 | 0.733333 |
| Logistic Regression | Permutation importance | 0.880000 | 0.600000 |

Random Forest had the highest observed mean
Spearman stability for both explanation methods.

Its Exact SHAP rankings were identical across
all five fitted model instances, producing
a mean Spearman value of 1.000000.

Exact SHAP achieved higher mean Spearman stability
than permutation importance for all three models
under the tested experimental conditions.

Decision Tree and Random Forest retained identical
top-two feature sets across splits under both methods.

Logistic Regression displayed greater variability
in its top-two feature sets, particularly for
permutation importance.

These ten pairwise comparisons are dependent
because they share the same five fitted models.
They must not be interpreted as ten independent
experimental repetitions.

![Figure 3: Stability across retrained models](../figures/rq3_explanation_stability.png)

**Figure 3.** Spearman and top-two Jaccard stability
across ten dependent training-split pairs for each
model and explanation method. Black diamonds mark
means; vertical lines indicate observed ranges.

### 5.4 RQ4: Performance Versus Explanation Stability

Table 5 combines the predictive-performance
summaries from RQ1 with mean Spearman stability
from RQ3.

**Table 5. Descriptive comparison of performance
and explanation stability.**

| Model | Mean balanced accuracy | SHAP stability | Permutation stability |
| --- | --- | --- | --- |
| Decision Tree | 0.759664 | 0.960000 | 0.884482 |
| Random Forest | 0.751996 | 1.000000 | 0.940000 |
| Logistic Regression | 0.755987 | 0.960000 | 0.880000 |

Decision Tree achieved the highest mean held-out
balanced accuracy, whereas Random Forest achieved
the highest mean explanation stability under both
methods.

Consequently, the model with the highest observed
predictive performance did not also have the
highest observed explanation stability.

The models had similar mean predictive performance.
The observed differences in rank stability should
therefore be interpreted alongside the limited
experimental design.

![Figure 4: Performance versus explanation stability](../figures/rq4_performance_vs_stability.png)

**Figure 4.** Mean held-out balanced accuracy
versus mean Spearman ranking stability. Points
represent model-method summaries; connecting
lines join the two methods within each model.
Both axes are cropped.

No regression, formal hypothesis test, or causal
inference is supported by these observations.

### 5.5 Summary of Experimental Findings

Across five predefined training splits, the three
model families achieved similar balanced accuracy.

Exact SHAP and permutation importance generally
agreed on the ordering of globally important
features in the evaluated configurations.

Explanation-ranking stability varied with both
model family and explanation method.

Random Forest showed the strongest observed
mean Spearman stability, while Decision Tree
showed the highest mean predictive performance.

These findings are descriptive and specific to
the synthetic dataset, model configurations,
and fixed explanation evaluation protocol.

## 6. Discussion

### 6.1 Predictive Performance and Explanation Stability

The experimental results illustrate an important
distinction between predictive performance and
explanation-ranking stability.

The three model families achieved similar mean
held-out balanced accuracy. Decision Tree produced
the highest observed mean, followed by Logistic
Regression and Random Forest.

However, the ranking of explanation stability did
not follow the same ordering.

Random Forest achieved the highest mean Spearman
stability under both Exact SHAP and permutation
importance, even though it had the lowest mean
balanced accuracy among the three tested models.

This observation indicates that predictive
performance and explanation stability describe
different properties of the fitted models.

A model can produce comparatively consistent
feature rankings without achieving the highest
predictive score.

Conversely, obtaining a slightly higher predictive
score does not guarantee more stable explanations.

Nevertheless, the differences in predictive
performance were small, and only three model
families were examined.

The experiment therefore does not establish a
general association, trade-off, or causal
relationship between accuracy and stability.

### 6.2 Agreement Between Explanation Methods

RQ2 demonstrated high agreement between Exact
SHAP and permutation-importance rankings within
the tested models.

Mean Spearman correlations exceeded 0.93 for
all three model families.

Additionally, the methods identified identical
top-two feature sets in 14 of the 15 model-split
comparisons.

This agreement suggests that the two approaches
often identified similar influential features
under the controlled evaluation configuration.

However, agreement between explanation methods
does not establish explanation correctness.

Both methods may reflect characteristics of the
same fitted model, dataset, and feature structure.

Agreement can occur even if the model itself
learns patterns that are undesirable or
unrepresentative of real-world decision processes.

Furthermore, the methods measure different
quantities.

Global SHAP importance summarizes absolute
contributions to predicted approval probability.

Permutation importance evaluates the reduction
in balanced accuracy after disrupting a feature.

Their scores therefore should not be interpreted
as interchangeable measurements.

The study compares ranking consistency rather
than equality of explanation magnitudes.

### 6.3 Differences Across Explanation Methods

RQ3 showed that Exact SHAP had higher mean
Spearman ranking stability than permutation
importance for each of the three model families.

This pattern was consistent across the observed
model-method summaries.

However, it should not be interpreted as proof
that Exact SHAP is universally more reliable.

The SHAP procedure used exact feature-attribution
calculation with a fixed background and
evaluation cohort.

The permutation procedure used 20 random
permutations per feature with a fixed seed.

These methods depend on different mathematical
definitions and computational procedures.

The experiment does not isolate the specific
reason for their observed stability differences.

It also does not examine alternative SHAP
backgrounds, evaluation cohorts, permutation
repeat counts, or explanation configurations.

Consequently, the comparison supports a
descriptive finding within the tested conditions,
not a general ranking of explanation methods.

### 6.4 Interpreting Top-Two Feature Stability

The top-two Jaccard metric provides a
complementary perspective to Spearman correlation.

Spearman correlation evaluates the entire
five-feature ranking.

Top-two Jaccard similarity focuses on whether
the two highest-ranked features remain the same.

These metrics can therefore reveal different
forms of ranking variation.

For example, a feature may change position
within the complete ranking without changing
the membership of the top-two feature set.

Conversely, exchanging a feature at the
second-place boundary can substantially reduce
the top-two Jaccard score.

With two-element feature sets, Jaccard similarity
can take only three values: 0, one-third, or 1.

This makes the measure relatively coarse.

Logistic Regression showed greater variation
in top-two feature membership than Decision
Tree and Random Forest in the tested study.

Nevertheless, those differences should not
be treated as evidence that the affected
features are causally important or unimportant.

### 6.5 Implications for Explainable and Trustworthy AI

The results support examining explanation
consistency alongside predictive performance.

In applications where users rely on explanations
to understand model behavior, changes in
feature rankings across retraining may warrant
additional investigation.

A useful evaluation process may therefore
consider multiple dimensions:

- Predictive performance on held-out data
- Agreement between explanation approaches
- Consistency across model retraining
- Sensitivity to evaluation and background data
- Whether explanations faithfully reflect
  model behavior

Our experiment directly evaluates the first
three dimensions and provides a descriptive
comparison between performance and stability.

It does not directly establish explanation
faithfulness, fairness, or robustness under
distribution shift.

These properties require additional experiments.

The findings are consistent with the broader
motivation in explainable AI research to avoid
treating predictive scores or individual
explanations as sufficient evidence of
model reliability.

### 6.6 Reproducibility and Research Scope

A strength of this study is its controlled
experimental design.

The training splits, model configurations,
evaluation observations, SHAP background,
permutation settings, and ranking rules
were specified explicitly.

The resulting research files were reproduced
successfully in a fresh Python environment
under the verified macOS ARM64 configuration.

This supports computational reproducibility
within the tested environment.

However, reproducibility does not establish
that the experimental findings generalize
to other datasets, models, or populations.

The study is best understood as an exploratory
demonstration of how explanation agreement
and retraining stability can be evaluated
systematically.

## 7. Threats to Validity and Limitations

Although the experiment follows a controlled and
reproducible methodology, several limitations
affect the interpretation and generalizability
of its findings.

### 7.1 Synthetic Data and External Validity

The study uses a synthetic loan-approval dataset
generated using predefined statistical rules.

Synthetic data make it possible to reproduce
experiments without using sensitive personal
financial information.

However, the generated observations may not
capture the complexity of real lending decisions,
including institutional practices, changing
economic conditions, or relationships among
features in actual applicant populations.

Consequently, the observed model performance
and explanation stability cannot be generalized
directly to real-world credit decisions.

The study does not assess real lending outcomes,
fairness across demographic groups, or the
consequences of deploying these models.

### 7.2 Limited Model and Training Configurations

The experiment examines three model families:

- Decision Tree
- Random Forest
- Logistic Regression

Each uses a fixed set of hyperparameters selected
before the main research experiments.

Alternative hyperparameter configurations may
produce different predictive performance,
feature rankings, or stability patterns.

The experiment also uses only five predefined
training/test splits.

This provides a useful controlled comparison,
but it does not represent the full range of
possible model configurations or training
sample variations.

The findings should therefore be interpreted
as specific to the tested experimental design.

### 7.3 Dependence and Statistical Conclusion Validity

The five training/test splits originate from
the same dataset and share observations.

They are not five independent datasets.

Likewise, the ten pairwise ranking comparisons
for each model-method combination reuse the
same five fitted models.

These ten comparisons are statistically
dependent and must not be treated as
independent experimental replicates.

The study reports descriptive statistics,
including means, standard deviations,
minimum values, and maximum values.

It does not perform formal hypothesis tests
or establish statistical significance.

The observed differences are therefore
insufficient to support general claims
about the superiority of a model family
or explanation method.

### 7.4 Explanation Measurement and Construct Validity

The study evaluates global feature-ranking
agreement and stability.

These measurements describe consistency in
the ordering of feature importance.

They do not directly establish explanation
faithfulness, correctness, causal importance,
fairness, or robustness to adversarial
manipulation.

Furthermore, Exact SHAP and permutation
importance quantify different properties
of model behavior.

Global SHAP importance summarizes absolute
feature contributions to predicted approval
probabilities.

Permutation importance measures decreases
in balanced accuracy after feature shuffling.

The study compares their rankings, not
their raw importance magnitudes.

A stable ranking may still be misleading
if a model has learned undesirable or
unrepresentative patterns.

Similarly, agreement between two explanation
methods does not constitute independent
proof of explanation correctness.

### 7.5 Evaluation, Background, and Ranking Choices

The explanation analyses use one fixed
200-observation evaluation cohort.

Exact SHAP additionally uses one fixed
100-observation background dataset.

Holding these datasets constant controls
variation from changing evaluation
observations and background selection.

However, the study does not evaluate
sensitivity to alternative evaluation
cohorts or background distributions.

Permutation importance uses 20 repeats
per feature and a fixed random seed.

Other permutation settings may yield
different importance estimates.

Ranking stability is measured using
Spearman correlation and top-two Jaccard
similarity across five original features.

With only five features, ranking metrics
may be sensitive to small changes in
importance ordering.

Top-two Jaccard similarity is particularly
coarse: for two-element sets, its possible
values are 0, one-third, and 1.

The study explicitly handles exact ties
and undefined measurements, but alternative
ranking metrics might reveal different
aspects of explanation variability.

### 7.6 Performance and Explanation Evaluation Differences

Predictive performance is measured on each
training split's corresponding held-out
test observations.

Explanation importance is calculated using
a separate fixed evaluation cohort.

The two analyses therefore describe
different evaluation measurements.

RQ4 compares their descriptive summaries,
but does not establish a direct causal
relationship between predictive accuracy
and explanation stability.

The observed model ordering may change
under alternative datasets, metrics,
model configurations, or evaluation
procedures.

### 7.7 Computational Reproducibility

The project records fixed random seeds,
model configurations, preprocessing rules,
explanation settings, and dependency versions.

All 11 saved research CSV files were
successfully reproduced in a fresh
Python environment on macOS ARM64.

This provides evidence of computational
reproducibility in the tested environment.

However, identical behavior has not been
verified across other operating systems,
processor architectures, or software
environments.

Computational reproducibility should also
be distinguished from external validity.

Reproducing the same numerical results
does not establish that the findings
generalize beyond the experimental setting.

### 7.8 Summary of Validity Boundaries

This research offers a controlled,
reproducible exploratory comparison of
explanation agreement and ranking stability.

Its conclusions are limited to the
specified synthetic dataset, model families,
training splits, explanation methods,
and evaluation configurations.

The findings motivate further investigation
but do not establish statistical
significance, causal relationships,
general explanation superiority,
or real-world deployment reliability.

## 8. Conclusion and Future Work

### 8.1 Conclusion

This study investigated the stability of global
machine learning explanations across different
model families and training-data splits.

We evaluated Decision Tree, Random Forest, and
Logistic Regression models using a synthetic
loan-approval dataset and five predefined
stratified training/test splits.

We compared model-agnostic Exact SHAP and
permutation importance using a separate fixed
evaluation cohort.

The investigation addressed four research
questions involving predictive performance,
explanation-method agreement, retraining
stability, and the relationship between
performance and explanation stability.

For RQ1, the three models achieved similar
mean balanced accuracy. Decision Tree had
the highest observed mean score of 0.759664,
but the differences between models were small.

For RQ2, Exact SHAP and permutation importance
showed high feature-ranking agreement.

Mean Spearman agreement ranged from
approximately 0.935 to 0.960 across the
three model families.

For RQ3, explanation stability varied across
models and explanation methods.

Random Forest showed the highest mean Spearman
stability under both explanation methods.

Its Exact SHAP feature rankings were identical
across all five tested training splits.

Exact SHAP also had higher observed mean
Spearman stability than permutation importance
for all three model families.

For RQ4, Decision Tree achieved the highest
mean predictive performance, while Random
Forest achieved the highest mean explanation
stability.

Thus, the highest observed predictive
performance did not coincide with the
highest observed explanation stability.

This finding illustrates why predictive
performance and explanation consistency
should be evaluated as distinct properties.

However, the study does not establish
statistical significance, causal relationships,
or general model superiority.

### 8.2 Research Contribution

The main contribution of this work is a
controlled and computationally reproducible
comparison of global explanation-ranking
agreement and retraining stability.

The experimental design applies consistent
feature definitions, fixed evaluation data,
predefined training splits, and explicit
ranking rules across three model families.

It combines two complementary ranking metrics:
Spearman correlation and top-two Jaccard
similarity.

The project also preserves individual
experimental results, analytical summaries,
and source code for reproducing the analyses.

A fresh-environment reproduction test
successfully verified all 11 research
CSV files on the tested macOS ARM64 setup.

The study does not introduce a new
explanation algorithm or claim a novel
theoretical framework.

Rather, it demonstrates an exploratory
evaluation procedure for comparing
explanation consistency across repeated
model training.

### 8.3 Future Research Directions

Several extensions could strengthen the
evidence obtained from this study.

**Real-world datasets.**

Future experiments could examine appropriately
licensed and ethically sourced real-world
datasets to evaluate whether the observed
patterns persist beyond synthetic data.

Such work would require careful consideration
of data privacy, sampling bias, and fairness.

**Additional model families and configurations.**

The study could be extended to gradient-boosted
trees, neural networks, and alternative
hyperparameter configurations.

This would help assess whether the observed
ranking patterns depend on the selected
model architectures.

**Additional training repetitions.**

Future work could investigate a larger number
of training splits or independently generated
datasets.

Experimental designs should account for
dependence between repeated measurements
when conducting statistical inference.

**Explanation sensitivity analysis.**

A natural extension would vary the SHAP
background, explanation evaluation cohort,
and permutation repeat count.

This could help separate variation associated
with model retraining from variation caused
by explanation settings.

**Additional stability measurements.**

Further experiments could compare rank-based
metrics with other measures of attribution
similarity, uncertainty, and feature-set
consistency.

These measurements may capture different
aspects of explanation variation.

**Faithfulness and robustness evaluation.**

Future research could investigate whether
stable feature rankings accurately reflect
model behavior and remain reliable under
distribution shifts or controlled
perturbations.

Such experiments would complement the
consistency measurements in this study.

### 8.4 Final Remarks

Explanation stability is one component of
evaluating machine learning systems, but
it should not be confused with explanation
correctness, fairness, or overall system
reliability.

The present results suggest that models
with similar predictive performance can
exhibit different levels of explanation
ranking consistency under retraining.

Within the limits of this synthetic-data
experiment, the findings support treating
explanation stability as a separate
descriptive evaluation dimension.

Further investigation across datasets,
model families, and experimental settings
is necessary before drawing broader
conclusions about trustworthy AI.

## References

[1] Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why Should I Trust You?”: Explaining the Predictions of Any Classifier. *Proceedings of ACM SIGKDD*. https://doi.org/10.1145/2939672.2939778

[2] Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems, 30*. https://arxiv.org/abs/1705.07874

[3] Fisher, A., Rudin, C., & Dominici, F. (2019). All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously. *Journal of Machine Learning Research, 20*(177), 1-81. https://www.jmlr.org/papers/v20/18-760.html

[4] Slack, D., Hilgard, S., Jia, E., Singh, S., & Lakkaraju, H. (2020). Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods. *Proceedings of ACM AIES*. https://doi.org/10.1145/3375627.3375830

[5] Gan, Y., Mao, Y., Zhang, X., Ji, S., Pu, Y., Han, M., Yin, J., & Wang, T. (2022). “Is Your Explanation Stable?”: A Robustness Evaluation Framework for Feature Attribution. *Proceedings of ACM CCS*. https://doi.org/10.1145/3548606.3559392

[6] Lin, L., & Wang, Y. (2025). SHAP Stability in Credit Risk Management: A Case Study in Credit Card Default Model. *Risks, 13*(12), 238. https://doi.org/10.3390/risks13120238

[7] Vahedi, S., Abayomi-Alli, A. A., Abayomi-Alli, O. O., & Stefanovič, P. (2026). A Governance-Oriented Evaluation of Explainable AI in Business Analytics. *Applied Sciences, 16*(13), 6427. https://doi.org/10.3390/app16136427
