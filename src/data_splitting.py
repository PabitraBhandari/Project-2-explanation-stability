"""Reproducible stratified splits for Project 2."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_generation import FEATURE_COLUMNS


SPLIT_SEEDS = (42, 52, 62, 72, 82)
TEST_SIZE = 0.25


def create_training_splits(
    dataset: pd.DataFrame,
) -> dict[int, tuple]:
    """Create five stratified train/test splits.

    Returns a dictionary indexed by random seed.
    Each value contains:
    (X_train, X_test, y_train, y_test).
    """

    required = set(FEATURE_COLUMNS + ["approved"])

    if not required.issubset(dataset.columns):
        raise ValueError("Dataset is missing required columns.")

    if not dataset.index.is_unique:
        raise ValueError("Dataset index must be unique.")

    X = dataset[FEATURE_COLUMNS].copy()
    y = dataset["approved"].copy()

    splits = {}

    for seed in SPLIT_SEEDS:
        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=seed,
                stratify=y,
            )
        )

        splits[seed] = (
            X_train,
            X_test,
            y_train,
            y_test,
        )

    return splits
