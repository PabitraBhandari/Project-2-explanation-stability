# Research Literature and References

Project: How Stable Are Machine Learning Explanations
Across Different Models and Data Splits?

Purpose:
Document published work that informs our research questions,
experimental methodology, and interpretation.

## Paper 1: Explainability Foundations

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016).
"Why Should I Trust You?": Explaining the Predictions
of Any Classifier.

Conference: ACM SIGKDD (KDD 2016)
DOI: https://doi.org/10.1145/2939672.2939778

Contribution:
Introduces LIME and SP-LIME.

Connection:
Explains why predictive accuracy alone is insufficient
to assess how a model makes decisions.

## Paper 2: Explanation Reliability

Slack, D., Hilgard, S., Jia, E., Singh, S.,
& Lakkaraju, H. (2020).
Fooling LIME and SHAP: Adversarial Attacks
on Post hoc Explanation Methods.

Conference: ACM AIES 2020
DOI: https://doi.org/10.1145/3375627.3375830

Contribution:
Demonstrates vulnerabilities of perturbation-based
post-hoc explanations to adversarial manipulation.

Connection:
Motivates careful interpretation of explanations
and recognition of their limitations.

## Paper 3: Explanation Stability

Gan, Y., Mao, Y., Zhang, X., Ji, S., Pu, Y.,
Han, M., Yin, J., & Wang, T. (2022).
"Is Your Explanation Stable?": A Robustness
Evaluation Framework for Feature Attribution.

Conference: ACM CCS 2022
DOI: https://doi.org/10.1145/3548606.3559392

Contribution:
Introduces MeTFA to quantify uncertainty and
improve feature-attribution stability.

Connection:
Motivates quantitative measurement of explanation
variability and robustness.

## Project 2 Research Direction

Research questions:
RQ1: Predictive performance across three models.
RQ2: Agreement between SHAP and permutation importance.
RQ3: Ranking stability across repeated training splits.
RQ4: Relationship between performance and explanation stability.

Important:
Project 2 investigates ranking stability under repeated
model training. It does not reproduce MeTFA or the
adversarial attacks from the cited papers.

## Literature Review Status

Initial three ACM papers: Reviewed.
Original SHAP paper: Preliminary notes completed; further critical reading remains.
Permutation importance foundations: Preliminary notes completed; further critical reading remains.
Additional stability literature: Preliminary synthesis completed; further review remains.

RQ1 through RQ4 experiments are complete. All 11 research CSV files passed fresh-environment reproduction. See the research findings log and reproducibility guide.
