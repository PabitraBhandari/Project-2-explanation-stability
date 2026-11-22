"""Exact SHAP explanation calculations for Project 2."""

import numpy as np
import pandas as pd
import shap

from src.data_generation import FEATURE_COLUMNS
from src.explanation_adapter import (
    make_approval_predictor,
    to_numeric_features,
)


SHAP_BACKGROUND_SIZE = 100
SHAP_MAX_EVALS = 32


def calculate_exact_shap(
    pipeline,
    evaluation_data: pd.DataFrame,
    background_data: pd.DataFrame,
):
    """Explain approval probabilities using five original features."""

    if len(evaluation_data) == 0:
        raise ValueError("Evaluation dataset cannot be empty.")

    if len(background_data) != SHAP_BACKGROUND_SIZE:
        raise ValueError(
            "SHAP background must contain exactly 100 rows."
        )

    evaluation = to_numeric_features(evaluation_data)
    background = to_numeric_features(background_data)

    predictor = make_approval_predictor(pipeline)

    masker = shap.maskers.Independent(
        background,
        max_samples=SHAP_BACKGROUND_SIZE,
    )

    explainer = shap.Explainer(
        predictor,
        masker,
        algorithm="exact",
        feature_names=FEATURE_COLUMNS,
    )

    explanation = explainer(
        evaluation,
        max_evals=SHAP_MAX_EVALS,
    )

    values = np.asarray(explanation.values)

    expected_shape = (
        len(evaluation_data),
        len(FEATURE_COLUMNS),
    )

    if values.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected SHAP shape: {values.shape}"
        )

    if not np.isfinite(values).all():
        raise RuntimeError(
            "SHAP returned non-finite attribution values."
        )

    # Check that SHAP attributions reconstruct
    # the model's predicted approval probabilities.
    predictions = predictor(evaluation)

    reconstructed = (
        np.asarray(explanation.base_values).reshape(-1)
        + values.sum(axis=1)
    )

    if not np.allclose(
        reconstructed,
        predictions,
        atol=1e-8,
        rtol=1e-8,
    ):
        raise RuntimeError(
            "SHAP additivity verification failed."
        )

    return explanation


def calculate_global_importance(
    explanation,
) -> pd.DataFrame:
    """Calculate mean absolute SHAP importance per feature."""

    values = np.asarray(explanation.values)

    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError("Expected five-feature explanations.")

    importance = np.abs(values).mean(axis=0)

    return pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_absolute_shap": importance,
    })
