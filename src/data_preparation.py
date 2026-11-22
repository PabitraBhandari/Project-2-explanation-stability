"""Prepare independent datasets for explanation analysis."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_generation import (
    FEATURE_COLUMNS,
    generate_loan_data,
)


EVALUATION_SEED = 2027
BACKGROUND_SEED = 2028
SAMPLING_SEED = 2030


def prepare_independent_datasets() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Create the fixed evaluation and SHAP reference datasets."""

    # Independent pool for explanation evaluation.
    evaluation_pool = generate_loan_data(
        n=700,
        seed=EVALUATION_SEED,
    )

    # Select 200 observations with class stratification.
    selected_indices, _ = train_test_split(
        np.arange(len(evaluation_pool)),
        train_size=200,
        random_state=SAMPLING_SEED,
        stratify=evaluation_pool["approved"],
    )

    fixed_evaluation = (
        evaluation_pool.iloc[selected_indices]
        .reset_index(drop=True)
    )

    # Independent SHAP reference distribution.
    background_data = generate_loan_data(
        n=100,
        seed=BACKGROUND_SEED,
    )

    # SHAP background needs predictors, not labels.
    shap_background = background_data[
        FEATURE_COLUMNS
    ].copy()

    return (
        evaluation_pool,
        fixed_evaluation,
        shap_background,
    )
