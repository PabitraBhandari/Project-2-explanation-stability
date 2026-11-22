"""Run reproducible permutation importance experiments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generation import (
    FEATURE_COLUMNS,
    generate_loan_data,
)
from src.data_preparation import prepare_independent_datasets
from src.data_splitting import (
    SPLIT_SEEDS,
    create_training_splits,
)
from src.models import MODEL_NAMES, create_model_pipeline
from src.permutation_analysis import (
    PERMUTATION_REPEATS,
    calculate_permutation_importance,
)


def run_permutation_experiment(smoke=False):
    """Evaluate importance on the fixed independent cohort."""

    original = generate_loan_data(n=700, seed=42)
    splits = create_training_splits(original)

    _, fixed_evaluation, _ = (
        prepare_independent_datasets()
    )

    if len(fixed_evaluation) != 200:
        raise RuntimeError("Expected 200 evaluation rows.")

    X_eval = fixed_evaluation[FEATURE_COLUMNS]
    y_eval = fixed_evaluation["approved"]

    seeds = SPLIT_SEEDS[:1] if smoke else SPLIT_SEEDS
    models = MODEL_NAMES[:1] if smoke else MODEL_NAMES

    summaries = []
    measurements = []

    for seed in seeds:
        X_train, _, y_train, _ = splits[seed]

        for model_name in models:
            pipeline = create_model_pipeline(model_name)

            # Fit preprocessing and classifier
            # using training observations only.
            pipeline.fit(X_train, y_train)

            summary, repeats = (
                calculate_permutation_importance(
                    pipeline,
                    X_eval,
                    y_eval,
                )
            )

            # Recalculate importance means
            # independently from saved repeats.
            calculated_means = (
                repeats.groupby("feature")["importance_drop"]
                .mean()
                .reindex(FEATURE_COLUMNS)
                .to_numpy()
            )

            if not np.allclose(
                calculated_means,
                summary["mean_importance"].to_numpy(),
                atol=1e-12,
                rtol=1e-12,
            ):
                raise RuntimeError(
                    f"Importance mismatch: {model_name}, {seed}"
                )

            if len(summary) != 5:
                raise RuntimeError("Expected five features.")

            if len(repeats) != 5 * PERMUTATION_REPEATS:
                raise RuntimeError(
                    "Unexpected permutation repeat count."
                )

            # Record the model and split for each result.
            summary.insert(0, "model", model_name)
            summary.insert(1, "split_seed", seed)

            repeats.insert(0, "model", model_name)
            repeats.insert(1, "split_seed", seed)

            summaries.append(summary)
            measurements.append(repeats)

            print(
                f"PASS: {model_name}, seed {seed}, "
                f"{len(repeats)} measurements"
            )

    global_df = pd.concat(
        summaries,
        ignore_index=True,
    )

    repeats_df = pd.concat(
        measurements,
        ignore_index=True,
    )

    combinations = len(seeds) * len(models)

    assert len(global_df) == combinations * 5
    assert len(repeats_df) == (
        combinations * 5 * PERMUTATION_REPEATS
    )

    assert not global_df.duplicated(
        ["model", "split_seed", "feature"]
    ).any()

    assert not repeats_df.duplicated(
        ["model", "split_seed", "feature", "repeat"]
    ).any()

    assert np.isfinite(
        global_df[
            [
                "mean_importance",
                "std_importance",
                "baseline_balanced_accuracy",
            ]
        ].to_numpy()
    ).all()

    assert np.isfinite(
        repeats_df["importance_drop"]
    ).all()

    return global_df, repeats_df


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Validate one model and split without saving.",
    )

    mode.add_argument(
        "--full",
        action="store_true",
        help="Run all 15 model-split combinations.",
    )

    args = parser.parse_args()

    global_df, repeats_df = run_permutation_experiment(
        smoke=args.smoke
    )

    if args.smoke:
        print("\nPASS: Permutation smoke test completed.")
        print("Global rows:", len(global_df))
        print("Repeat rows:", len(repeats_df))
        print("No research results saved.")
        return

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    global_df.to_csv(
        output / "permutation_global_importance.csv",
        index=False,
    )

    repeats_df.to_csv(
        output / "permutation_repeats.csv",
        index=False,
    )

    print("\nPASS: Full permutation experiment completed.")
    print("Global rows:", len(global_df))
    print("Repeat rows:", len(repeats_df))
    print("Research results saved in results/")


if __name__ == "__main__":
    main()
