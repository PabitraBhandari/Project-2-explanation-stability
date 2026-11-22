"""Numeric adapter for model-agnostic Exact SHAP."""

import numpy as np
import pandas as pd

from src.data_generation import FEATURE_COLUMNS


EDUCATION_ENCODING = {
    "Not Graduate": 0,
    "Graduate": 1,
}

EMPLOYMENT_ENCODING = {
    "No": 0,
    "Yes": 1,
}


def to_numeric_features(
    data: pd.DataFrame,
) -> np.ndarray:
    """Encode five original features for Exact SHAP."""

    x = data.loc[:, FEATURE_COLUMNS].copy()

    x["education"] = x["education"].map(
        EDUCATION_ENCODING
    )

    x["self_employed"] = x["self_employed"].map(
        EMPLOYMENT_ENCODING
    )

    values = x.to_numpy(dtype=float)

    _validate_numeric_features(values)

    return values


def _validate_numeric_features(
    values: np.ndarray,
) -> None:
    """Reject invalid or unexpected feature values."""

    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError(
            "Expected a two-dimensional array "
            "with five original features."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite or unknown feature values."
        )

    for column in (2, 3, 4):
        if not np.isin(
            values[:, column], [0, 1]
        ).all():
            raise ValueError(
                f"Invalid binary feature at column {column}."
            )


def restore_original_features(
    values: np.ndarray,
) -> pd.DataFrame:
    """Restore categorical labels for model prediction."""

    values = np.asarray(values, dtype=float)

    _validate_numeric_features(values)

    x = pd.DataFrame(
        values,
        columns=FEATURE_COLUMNS,
    )

    x["education"] = x["education"].map({
        0.0: "Not Graduate",
        1.0: "Graduate",
    })

    x["self_employed"] = x["self_employed"].map({
        0.0: "No",
        1.0: "Yes",
    })

    return x


def make_approval_predictor(pipeline):
    """Return SHAP-compatible approval probability function."""

    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "classes_"):
        raise ValueError(
            "Pipeline must be fitted before creating "
            "the SHAP prediction adapter."
        )

    classes = np.asarray(classifier.classes_)

    if not np.array_equal(classes, [0, 1]):
        raise ValueError(
            "Expected fitted binary classes [0, 1]."
        )

    approval_index = 1

    def predict_approved(values):
        restored = restore_original_features(values)

        return pipeline.predict_proba(
            restored
        )[:, approval_index]

    return predict_approved
