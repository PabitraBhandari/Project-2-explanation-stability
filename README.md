# How Stable Are Machine Learning Explanations Across Different Models and Data Splits?

An independent, reproducible research project investigating the
stability of machine learning explanations across model families
and training-data splits.

The study compares model-agnostic Exact SHAP and permutation
importance on synthetic loan-approval data.

## Project Status

- RQ1 to RQ4 experiments: Completed
- Scientific and numerical audits: Completed
- Research paper: Completed in Markdown
- Research figures: Four completed in PNG and PDF
- Reproducibility: Verified on Python 3.12.13, macOS ARM64
- Portfolio presentation: Phase 5 in progress

## Research Questions

**RQ1: Predictive Performance**

How do Decision Tree, Random Forest, and Logistic Regression
models differ in predictive performance?

**RQ2: Explanation Agreement**

How consistently do SHAP and permutation importance identify
influential features?

**RQ3: Explanation Stability**

How stable are feature-importance rankings across different
training/test splits?

**RQ4: Performance Versus Stability**

Does higher predictive performance correspond to more stable
explanations?

## Experimental Design

### Dataset

- Synthetic binary loan-approval dataset
- 700 original observations
- Five input features
- Five predefined stratified 75/25 training/test splits

Original features:

- income
- loan_amount
- credit_history
- education
- self_employed

### Models

- Decision Tree
- Random Forest
- Logistic Regression

All models use scikit-learn pipelines with preprocessing
fitted exclusively on their training observations.

### Explanation Methods

**Exact SHAP**

- Model-agnostic Exact SHAP
- Approval-probability explanations
- Fixed independent background of 100 observations
- Global importance calculated using mean absolute SHAP values

**Permutation Importance**

- Balanced accuracy scoring
- 20 repeats per original feature
- Fixed independent evaluation cohort of 200 observations

### Ranking Metrics

- Spearman rank correlation
- Top-two Jaccard similarity
- Average ranks for tied feature importance
- Explicit handling of undefined rankings

## Key Research Findings

### RQ1: Predictive Performance

| Model | Mean Balanced Accuracy |
|---|---:|
| Decision Tree | 0.7597 |
| Random Forest | 0.7520 |
| Logistic Regression | 0.7560 |

Predictive performance was similar across the three models.

### RQ2: Explanation Agreement

Mean Spearman correlation between SHAP and permutation
importance rankings:

| Model | Mean Spearman |
|---|---:|
| Decision Tree | 0.9349 |
| Random Forest | 0.9600 |
| Logistic Regression | 0.9400 |

Both methods showed high positive ranking agreement within
the tested experimental configurations.

### RQ3: Explanation Stability

Mean Spearman rank stability across ten training-split pairs:

| Model | Exact SHAP | Permutation |
|---|---:|---:|
| Decision Tree | 0.9600 | 0.8845 |
| Random Forest | 1.0000 | 0.9400 |
| Logistic Regression | 0.9600 | 0.8800 |

Random Forest showed the highest observed mean ranking
stability for both explanation methods.

Exact SHAP produced higher mean rank stability than
permutation importance for all three models.

### RQ4: Performance Versus Stability

Decision Tree achieved the highest observed mean balanced
accuracy, while Random Forest achieved the highest observed
mean explanation stability.

The ordering of predictive performance therefore did not
match the ordering of explanation stability in this experiment.

This is a descriptive finding, not a general statistical
or causal conclusion.

## Research Outputs

The completed independent research paper includes
the experimental methodology, results, discussion,
limitations, and academic references.

**Research Paper:** [Read PDF](report/research_paper.pdf) | [Read Markdown](report/research_paper.md)

### Research Figures

| Research Question | PNG | PDF |
|---|---|---|
| RQ1: Predictive Performance | [View](figures/rq1_predictive_performance.png) | [View](figures/rq1_predictive_performance.pdf) |
| RQ2: Explanation Agreement | [View](figures/rq2_explanation_agreement.png) | [View](figures/rq2_explanation_agreement.pdf) |
| RQ3: Explanation Stability | [View](figures/rq3_explanation_stability.png) | [View](figures/rq3_explanation_stability.pdf) |
| RQ4: Performance Versus Stability | [View](figures/rq4_performance_vs_stability.png) | [View](figures/rq4_performance_vs_stability.pdf) |

### Featured Research Figures

**RQ2: Agreement between explanation methods**

![RQ2 explanation agreement](figures/rq2_explanation_agreement.png)

**RQ3: Stability across training splits**

![RQ3 explanation stability](figures/rq3_explanation_stability.png)

These figures describe the tested configurations.
They do not establish statistical significance or causality.

## Reproduce the Research

The experiment was successfully reproduced in a fresh
Python 3.12.13 environment on macOS ARM64.

Create and activate a Python 3.12 environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install -r requirements-lock.txt
```

Run the complete reproduction and verification process:

```bash
python -m src.reproduce_all
```

The script independently regenerates and compares all
11 research CSV files.

Original saved results are preserved.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for complete
instructions and experimental settings.

## Repository Structure

- `src/`: Dataset generation, models, explanation methods,
  research analyses, and reproduction script
- `results/`: Verified research CSV files
- `research_log/`: Research protocols, hypotheses, audits,
  findings, and limitations
- `references/`: Research literature and synthesis
- `figures/`: Research visualizations
- `report/`: Formal research report
- `notebooks/`: Exploratory notebooks
- `requirements.txt`: Primary Python dependencies
- `requirements-lock.txt`: Complete pinned dependencies

## Research Limitations

The study uses synthetic data, three model families,
and five overlapping training splits.

Pairwise split comparisons are statistically dependent.

A fixed evaluation cohort and SHAP background were used;
their variability was not investigated.

Explanation stability does not establish explanation
faithfulness, fairness, safety, or real-world reliability.

The findings do not establish statistical significance,
causal relationships, or general model superiority.

See the detailed
[verified findings and limitations](research_log/phase3_findings_and_limitations.md).

## Research Purpose

This is an independent research portfolio project exploring
explainable AI, reliability, and trustworthy machine learning.

It supports further academic research and applications to
Computer Science PhD programs.
