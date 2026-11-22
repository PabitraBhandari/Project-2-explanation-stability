"""RQ1: Predictive performance across model families and splits."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data_generation import generate_loan_data
from src.data_splitting import (
    SPLIT_SEEDS,
    create_training_splits,
)
from src.models import MODEL_NAMES, create_model_pipeline


def evaluate_rq1() -> pd.DataFrame:
    """Evaluate the frozen model configurations on five splits."""

    dataset = generate_loan_data(n=700, seed=42)
    splits = create_training_splits(dataset)

    # Pre-experiment consistency checks.
    assert dataset["approved"].value_counts().to_dict() == {
        0: 223,
        1: 477,
    }

    partitions = [
        frozenset(splits[seed][1].index)
        for seed in SPLIT_SEEDS
    ]
    assert len(set(partitions)) == 5

    records = []

    for seed in SPLIT_SEEDS:
        X_train, X_test, y_train, y_test = splits[seed]

        assert len(X_train) == 525
        assert len(X_test) == 175
        assert X_train.index.is_unique
        assert set(X_train.index).isdisjoint(X_test.index)

        for model_name in MODEL_NAMES:
            pipeline = create_model_pipeline(model_name)

            # Preprocessing and classifier are fitted
            # exclusively on the training observations.
            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            balanced_accuracy = balanced_accuracy_score(
                y_test, predictions
            )

            matrix = confusion_matrix(
                y_test, predictions, labels=[0, 1]
            )

            precision, recall, _, _ = (
                precision_recall_fscore_support(
                    y_test,
                    predictions,
                    labels=[0, 1],
                    zero_division=np.nan,
                )
            )

            tn, fp, fn, tp = matrix.ravel()

            records.append({
                "model": model_name,
                "split_seed": seed,
                "balanced_accuracy": balanced_accuracy,
                "precision_class_0": precision[0],
                "recall_class_0": recall[0],
                "precision_class_1": precision[1],
                "recall_class_1": recall[1],
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            })

    return pd.DataFrame(records)


def summarize_rq1(results: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive performance summaries."""

    summary = (
        results.groupby("model", sort=False)[
            "balanced_accuracy"
        ]
        .agg(
            n_splits="count",
            mean="mean",
            std="std",
            minimum="min",
            maximum="max",
        )
        .reset_index()
    )

    # pandas std uses sample SD (ddof=1).
    return summary
