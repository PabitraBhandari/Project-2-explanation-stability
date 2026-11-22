"""RQ4: Descriptive performance and explanation stability comparison."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import MODEL_NAMES
from src.data_splitting import SPLIT_SEEDS


METHODS = ("exact_shap", "permutation_importance")


def validate_performance(details, summary):
    """Check the RQ1 results against their split-level records."""

    expected = {
        (model, seed)
        for model in MODEL_NAMES
        for seed in SPLIT_SEEDS
    }

    actual = set(
        details[["model", "split_seed"]]
        .itertuples(index=False, name=None)
    )

    if actual != expected or len(details) != 15:
        raise ValueError("Unexpected RQ1 split records.")

    if summary["model"].duplicated().any():
        raise ValueError("Duplicate RQ1 model summaries.")

    if set(summary["model"]) != set(MODEL_NAMES):
        raise ValueError("Unexpected RQ1 models.")

    for model in MODEL_NAMES:
        values = details.loc[
            details["model"] == model,
            "balanced_accuracy",
        ]

        saved = summary.loc[
            summary["model"] == model
        ].iloc[0]

        if not (
            len(values) == 5
            and saved["n_splits"] == 5
        ):
            raise ValueError("Unexpected RQ1 split count.")

        checks = {
            "mean": values.mean(),
            "std": values.std(ddof=1),
            "minimum": values.min(),
            "maximum": values.max(),
        }

        for column, calculated in checks.items():
            if not np.isclose(
                saved[column],
                calculated,
                atol=1e-12,
                rtol=1e-12,
            ):
                raise ValueError(
                    f"RQ1 mismatch: {model}, {column}"
                )


def validate_stability(details, summary):
    """Check RQ3 summaries against the original split pairs."""

    expected = {
        (model, method, a, b)
        for model in MODEL_NAMES
        for method in METHODS
        for a, b in combinations(SPLIT_SEEDS, 2)
    }

    keys = [
        "model",
        "method",
        "split_seed_a",
        "split_seed_b",
    ]

    actual = set(
        details[keys].itertuples(index=False, name=None)
    )

    if actual != expected or len(details) != 60:
        raise ValueError("Unexpected RQ3 split pairs.")

    if summary.duplicated(["model", "method"]).any():
        raise ValueError("Duplicate RQ3 summaries.")

    if len(summary) != 6:
        raise ValueError("Expected six RQ3 summaries.")

    for model in MODEL_NAMES:
        for method in METHODS:
            group = details.loc[
                (details["model"] == model)
                & (details["method"] == method)
            ]

            saved_rows = summary.loc[
                (summary["model"] == model)
                & (summary["method"] == method)
            ]

            if len(group) != 10 or len(saved_rows) != 1:
                raise ValueError("Unexpected RQ3 group.")

            saved = saved_rows.iloc[0]

            if saved["n_pairs"] != 10:
                raise ValueError("Unexpected RQ3 pair count.")

            for metric, flag in [
                ("spearman", "spearman_defined"),
                ("top_two_jaccard", "jaccard_defined"),
            ]:
                if not (
                    group[flag] == group[metric].notna()
                ).all():
                    raise ValueError("RQ3 definition mismatch.")

                values = group[metric].dropna()

                if saved[f"{metric}_defined"] != len(values):
                    raise ValueError("RQ3 count mismatch.")

                if saved[f"{metric}_undefined"] != 10 - len(values):
                    raise ValueError("RQ3 undefined count mismatch.")

                recorded_mean = saved[f"{metric}_mean"]

                if len(values):
                    if not np.isclose(
                        recorded_mean,
                        values.mean(),
                        atol=1e-12,
                    ):
                        raise ValueError("RQ3 mean mismatch.")
                elif not pd.isna(recorded_mean):
                    raise ValueError("Expected undefined RQ3 mean.")


def run_rq4_relationship(smoke=False):
    """Join validated RQ1 and RQ3 model-level summaries."""

    performance_details = pd.read_csv(
        "results/rq1_performance_by_split.csv"
    )

    performance = pd.read_csv(
        "results/rq1_performance_summary.csv"
    )

    stability_details = pd.read_csv(
        "results/rq3_stability_by_pair.csv"
    )

    stability = pd.read_csv(
        "results/rq3_stability_summary.csv"
    )

    validate_performance(
        performance_details,
        performance,
    )

    validate_stability(
        stability_details,
        stability,
    )

    performance_columns = performance[
        ["model", "n_splits", "mean", "std",
         "minimum", "maximum"]
    ].rename(columns={
        "n_splits": "performance_splits",
        "mean": "mean_test_balanced_accuracy",
        "std": "std_test_balanced_accuracy",
        "minimum": "min_test_balanced_accuracy",
        "maximum": "max_test_balanced_accuracy",
    })

    stability_columns = stability[
        [
            "model",
            "method",
            "n_pairs",
            "spearman_defined",
            "spearman_undefined",
            "spearman_mean",
            "top_two_jaccard_defined",
            "top_two_jaccard_undefined",
            "top_two_jaccard_mean",
        ]
    ].rename(columns={
        "n_pairs": "stability_pairs",
        "spearman_mean": "mean_stability_spearman",
        "top_two_jaccard_mean": "mean_stability_jaccard",
    })

    combined = stability_columns.merge(
        performance_columns,
        on="model",
        how="inner",
        validate="many_to_one",
    )

    expected = {
        (model, method)
        for model in MODEL_NAMES
        for method in METHODS
    }

    actual = set(
        combined[["model", "method"]]
        .itertuples(index=False, name=None)
    )

    if actual != expected or len(combined) != 6:
        raise RuntimeError("Incomplete RQ4 comparisons.")

    if not (
        combined["performance_splits"] == 5
    ).all():
        raise RuntimeError("Unexpected performance split counts.")

    if not (
        combined["stability_pairs"] == 10
    ).all():
        raise RuntimeError("Unexpected stability pair counts.")

    # Each model has one performance summary, shared by
    # its two explanation methods.
    for model in MODEL_NAMES:
        rows = combined[combined["model"] == model]

        if rows["mean_test_balanced_accuracy"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent performance for {model}."
            )

    if smoke:
        return combined[
            combined["model"] == MODEL_NAMES[0]
        ].copy()

    return combined


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--smoke",
        action="store_true",
    )

    mode.add_argument(
        "--full",
        action="store_true",
    )

    args = parser.parse_args()

    comparison = run_rq4_relationship(
        smoke=args.smoke
    )

    print("\nRQ4 DESCRIPTIVE COMPARISON:")
    print(
        comparison[
            [
                "model",
                "method",
                "mean_test_balanced_accuracy",
                "mean_stability_spearman",
                "mean_stability_jaccard",
            ]
        ].to_string(index=False)
    )

    if args.smoke:
        print("\nPASS: RQ4 smoke test completed.")
        print("Rows:", len(comparison))
        print("No research results saved.")
        return

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output / "rq4_performance_stability_comparison.csv",
        index=False,
        float_format="%.17g",
    )

    print("\nPASS: Full RQ4 comparison completed.")
    print("Rows:", len(comparison))
    print("Research results saved in results/")


if __name__ == "__main__":
    main()
