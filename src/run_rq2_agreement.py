"""RQ2: Agreement between SHAP and permutation rankings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generation import FEATURE_COLUMNS
from src.data_splitting import SPLIT_SEEDS
from src.models import MODEL_NAMES
from src.ranking_metrics import compare_rankings


KEYS = ["model", "split_seed", "feature"]


def validate_input(frame, importance_column, name):
    """Check completeness and integrity of saved importance."""

    required = set(KEYS + [importance_column])

    if not required.issubset(frame.columns):
        raise ValueError(f"{name}: Missing required columns.")

    if frame.duplicated(KEYS).any():
        raise ValueError(f"{name}: Duplicate importance records.")

    expected = {
        (model, seed, feature)
        for model in MODEL_NAMES
        for seed in SPLIT_SEEDS
        for feature in FEATURE_COLUMNS
    }

    actual = set(
        frame[KEYS].itertuples(index=False, name=None)
    )

    if actual != expected:
        raise ValueError(
            f"{name}: Incomplete or unexpected combinations."
        )

    values = frame[importance_column].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{name}: Non-finite importance.")


def get_importance(frame, model, seed, column):
    """Extract five original features in consistent order."""

    selection = frame.loc[
        (frame["model"] == model)
        & (frame["split_seed"] == seed),
        ["feature", column],
    ]

    return (
        selection.set_index("feature")[column]
        .reindex(FEATURE_COLUMNS)
    )


def metric_summary(group, column):
    """Retain defined and undefined counts and descriptions."""

    values = group[column].dropna()

    result = {
        f"{column}_defined": int(len(values)),
        f"{column}_undefined": int(len(group) - len(values)),
    }

    for statistic in ["mean", "median", "min", "max"]:
        result[f"{column}_{statistic}"] = (
            float(getattr(values, statistic)())
            if len(values)
            else np.nan
        )

    return result


def summarize_agreement(comparisons):
    """Create descriptive summaries for each model."""

    records = []

    for model in MODEL_NAMES:
        group = comparisons.loc[
            comparisons["model"] == model
        ]

        record = {
            "model": model,
            "n_splits": len(group),
            "shap_boundary_tie_count": int(
                group["top_two_boundary_tie_a"].sum()
            ),
            "permutation_boundary_tie_count": int(
                group["top_two_boundary_tie_b"].sum()
            ),
        }

        record.update(
            metric_summary(group, "spearman")
        )

        record.update(
            metric_summary(group, "top_two_jaccard")
        )

        records.append(record)

    return pd.DataFrame(records)


def run_rq2_agreement(smoke=False):
    """Compare SHAP and permutation rankings by model and split."""

    shap = pd.read_csv(
        "results/shap_global_importance.csv"
    )

    permutation = pd.read_csv(
        "results/permutation_global_importance.csv"
    )

    validate_input(
        shap,
        "mean_absolute_shap",
        "SHAP",
    )

    validate_input(
        permutation,
        "mean_importance",
        "Permutation",
    )

    combinations = [
        (model, seed)
        for model in MODEL_NAMES
        for seed in SPLIT_SEEDS
    ]

    if smoke:
        combinations = combinations[:1]

    records = []

    for model, seed in combinations:
        shap_values = get_importance(
            shap,
            model,
            seed,
            "mean_absolute_shap",
        )

        permutation_values = get_importance(
            permutation,
            model,
            seed,
            "mean_importance",
        )

        comparison = compare_rankings(
            shap_values,
            permutation_values,
        )

        for metric in ["spearman", "top_two_jaccard"]:
            value = comparison[metric]

            if np.isfinite(value) and not (
                -1.0 - 1e-12 <= value <= 1.0 + 1e-12
            ):
                raise RuntimeError(
                    f"Invalid {metric}: {model}, {seed}"
                )

        records.append({
            "model": model,
            "split_seed": seed,
            **comparison,
        })

        print(
            f"PASS: {model}, seed {seed}, "
            f"Spearman={comparison['spearman']:.4f}, "
            f"Jaccard={comparison['top_two_jaccard']:.4f}"
        )

    comparisons = pd.DataFrame(records)

    if comparisons.duplicated(["model", "split_seed"]).any():
        raise RuntimeError("Duplicate model-split comparisons.")

    if len(comparisons) != len(combinations):
        raise RuntimeError("Unexpected comparison count.")

    if smoke:
        return comparisons, None

    summary = summarize_agreement(comparisons)

    if len(summary) != len(MODEL_NAMES):
        raise RuntimeError("Unexpected model summary count.")

    return comparisons, summary


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Test one model-split comparison without saving.",
    )

    mode.add_argument(
        "--full",
        action="store_true",
        help="Calculate all RQ2 comparisons.",
    )

    args = parser.parse_args()

    comparisons, summary = run_rq2_agreement(
        smoke=args.smoke
    )

    if args.smoke:
        print("\nPASS: RQ2 smoke test completed.")
        print("Comparisons:", len(comparisons))
        print("No research results saved.")
        return

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    comparisons.to_csv(
        output / "rq2_agreement_by_split.csv",
        index=False,
        float_format="%.17g",
    )

    summary.to_csv(
        output / "rq2_agreement_summary.csv",
        index=False,
        float_format="%.17g",
    )

    print("\nPASS: Full RQ2 agreement analysis completed.")
    print("Comparisons:", len(comparisons))
    print("Model summaries:", len(summary))
    print("Research results saved in results/")


if __name__ == "__main__":
    main()
