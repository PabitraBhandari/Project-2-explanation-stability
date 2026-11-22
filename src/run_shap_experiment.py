"""Run reproducible Exact SHAP experiments for Project 2."""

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
from src.exact_shap import (
    calculate_exact_shap,
    calculate_global_importance,
)


def run_shap_experiment(smoke: bool = False):
    """Calculate individual and global SHAP explanations."""

    original = generate_loan_data(n=700, seed=42)
    splits = create_training_splits(original)

    _, fixed_evaluation, background = (
        prepare_independent_datasets()
    )

    if len(fixed_evaluation) != 200:
        raise RuntimeError("Expected 200 evaluation rows.")

    if len(background) != 100:
        raise RuntimeError("Expected 100 background rows.")

    seeds = SPLIT_SEEDS
    models = MODEL_NAMES

    if smoke:
        seeds = SPLIT_SEEDS[:1]
        models = MODEL_NAMES[:1]
        fixed_evaluation = fixed_evaluation.iloc[:2]

    X_evaluation = fixed_evaluation[FEATURE_COLUMNS]
    y_evaluation = fixed_evaluation["approved"]

    local_results = []
    global_results = []

    for seed in seeds:
        X_train, _, y_train, _ = splits[seed]

        for model_name in models:
            pipeline = create_model_pipeline(model_name)
            pipeline.fit(X_train, y_train)

            explanation = calculate_exact_shap(
                pipeline=pipeline,
                evaluation_data=X_evaluation,
                background_data=background,
            )

            values = np.asarray(explanation.values)

            baselines = np.asarray(
                explanation.base_values
            ).reshape(-1)

            probabilities = pipeline.predict_proba(
                X_evaluation
            )[:, 1]

            reconstructed = baselines + values.sum(axis=1)

            if not np.allclose(
                reconstructed,
                probabilities,
                atol=1e-8,
                rtol=1e-8,
            ):
                raise RuntimeError(
                    f"Additivity failed: {model_name}, {seed}"
                )

            # Preserve individual feature attributions.
            local = pd.DataFrame(
                values,
                columns=[
                    f"shap_{feature}"
                    for feature in FEATURE_COLUMNS
                ],
            )

            local.insert(0, "model", model_name)
            local.insert(1, "split_seed", seed)
            local.insert(
                2,
                "evaluation_row",
                np.arange(len(local)),
            )

            local["actual_approved"] = (
                y_evaluation.to_numpy()
            )
            local["base_value"] = baselines
            local["predicted_probability"] = probabilities

            local_results.append(local)

            # Preserve global importance without rounding.
            importance = calculate_global_importance(
                explanation
            )

            importance.insert(0, "model", model_name)
            importance.insert(1, "split_seed", seed)

            global_results.append(importance)

            print(
                f"PASS: {model_name}, seed {seed}, "
                f"{len(local)} explanations"
            )

    local_df = pd.concat(
        local_results,
        ignore_index=True,
    )

    global_df = pd.concat(
        global_results,
        ignore_index=True,
    )

    expected_models = len(models) * len(seeds)
    expected_rows = expected_models * len(fixed_evaluation)

    assert len(local_df) == expected_rows
    assert len(global_df) == expected_models * 5

    assert not local_df.duplicated(
        ["model", "split_seed", "evaluation_row"]
    ).any()

    assert not global_df.duplicated(
        ["model", "split_seed", "feature"]
    ).any()

    return local_df, global_df


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Test one model on two observations.",
    )

    mode.add_argument(
        "--full",
        action="store_true",
        help="Run all 15 model-split explanations.",
    )

    args = parser.parse_args()

    local, global_importance = run_shap_experiment(
        smoke=args.smoke
    )

    if args.smoke:
        print("\nPASS: SHAP smoke test completed.")
        print("Individual rows:", len(local))
        print("Global rows:", len(global_importance))
        print("No research results saved.")
        return

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    local.to_csv(
        output / "shap_local_attributions.csv",
        index=False,
    )

    global_importance.to_csv(
        output / "shap_global_importance.csv",
        index=False,
    )

    print("\nPASS: Full SHAP experiment completed.")
    print("Individual rows:", len(local))
    print("Global rows:", len(global_importance))
    print("Research results saved in results/")


if __name__ == "__main__":
    main()
