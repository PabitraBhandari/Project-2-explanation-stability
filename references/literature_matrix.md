# Project 2 — Literature Review Matrix

## Research Focus
Global explanation-ranking stability across
different ML models and repeated data splits.

## 1. Ribeiro et al. (2016)
Title: "Why Should I Trust You?": Explaining the Predictions of Any Classifier
Venue: ACM KDD
DOI: https://doi.org/10.1145/2939672.2939778

Contribution:
Introduces LIME and SP-LIME.

Relevance:
Motivates investigating explanations alongside
predictive performance.

Limitation for our purposes:
Does not directly evaluate our proposed
repeated-retraining ranking comparisons.

## 2. Slack et al. (2020)
Title: Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods
Venue: ACM AIES
DOI: https://doi.org/10.1145/3375627.3375830

Contribution:
Demonstrates adversarial vulnerabilities in
perturbation-based explanations.

Relevance:
Helps distinguish explanation stability
from faithfulness and fairness.

Limitation for our purposes:
Focuses on adversarial manipulation rather
than ordinary retraining variation.

## 3. Gan et al. (2022)
Title: "Is your explanation stable?": A Robustness Evaluation Framework for Feature Attribution
Venue: ACM CCS
DOI: https://doi.org/10.1145/3548606.3559392

Contribution:
Proposes MeTFA for attribution uncertainty
and improved stability.

Relevance:
Provides motivation for quantitative
explanation-stability assessment.

Limitation for our purposes:
Its principal experiments investigate
input perturbations and sampling effects,
not our specific repeated-retraining protocol.

## 4. Lundberg and Lee (2017)
Title: A Unified Approach to Interpreting Model Predictions
Venue: NeurIPS
URL: https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

Contribution:
Introduces the SHAP framework.

Relevance:
Provides the theoretical foundation for
one of our explanation methods.

Status:
Detailed methodological reading pending.

## 5. Fisher, Rudin, and Dominici (2019)
Title: All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously
Venue: Journal of Machine Learning Research
URL: https://www.jmlr.org/papers/v20/18-760.html

Contribution:
Studies model reliance and the range of
variable importance across well-performing models.

Relevance:
Directly informs our interpretation of
importance differences between models.

Status:
Detailed methodological reading pending.

## Questions for Our Literature Review

1. Which aspects of explanation stability have
   already been investigated?

2. How does retraining instability differ from
   input-perturbation instability?

3. How can we compare SHAP and permutation
   importance without treating them as identical?

4. What evidence would justify a claim about
   explanation stability?

5. What is the limited, defensible contribution
   of Project 2?

## Status
Initial literature matrix drafted.
Formal critical review remains in progress.
No novelty claims established.
