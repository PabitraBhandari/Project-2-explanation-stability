"""Permutation-importance calculations for Project 2."""

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score

from src.data_generation import FEATURE_COLUMNS


PERMUTATION_REPEATS = 20
PERMUTATION_SEED = 31416


def calculate_permutation_importance(
    pipeline,
    evaluation_data: pd.DataFrame,
    evaluation_labels: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure feature importance on the fixed evaluation cohort."""

    if list(evaluation_data.columns) != FEATURE_COLUMNS:
        raise ValueError("Unexpected feature columns or ordering.")

    if len(evaluation_data) != 200:
        raise ValueError("Expected 200 evaluation observations.")

    if not evaluation_data.index.equals(evaluation_labels.index):
        raise ValueError("Evaluation features and labels are misaligned.")

    if set(evaluation_labels.unique()) != {0, 1}:
        raise ValueError("Both approval classes are required.")

    predictions = pipeline.predict(evaluation_data)

    baseline = balanced_accuracy_score(
        evaluation_labels,
        predictions,
    )

    result = permutation_importance(
        estimator=pipeline,
        X=evaluation_data,
        y=evaluation_labels,
        scoring="balanced_accuracy",
        n_repeats=PERMUTATION_REPEATS,
        random_state=PERMUTATION_SEED,
        n_jobs=1,
        max_samples=1.0,
    )

    expected_shape = (
        len(FEATURE_COLUMNS),
        PERMUTATION_REPEATS,
    )

    if result.importances.shape != expected_shape:
        raise RuntimeError("Unexpected permutation result shape.")

    if not np.isfinite(result.importances).all():
        raise RuntimeError("Non-finite permutation importance.")

    # Aggregate results for the five original features.
    summary = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_importance": result.importances_mean,
        "std_importance": result.importances_std,
        "baseline_balanced_accuracy": baseline,
    })

    # Preserve all individual permutation measurements.
    records = []

    for feature_index, feature in enumerate(FEATURE_COLUMNS):
        for repeat_index in range(PERMUTATION_REPEATS):
            records.append({
                "feature": feature,
                "repeat": repeat_index + 1,
                "importance_drop": float(
                    result.importances[
                        feature_index,
                        repeat_index,
                    ]
                ),
            })

    repeats = pd.DataFrame(records)

    return summary, repeats
