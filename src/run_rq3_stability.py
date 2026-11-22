"""RQ3: Explanation ranking stability across training splits."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import MODEL_NAMES
from src.data_splitting import SPLIT_SEEDS
from src.ranking_metrics import compare_rankings
from src.run_rq2_agreement import (
    get_importance,
    metric_summary,
    validate_input,
)


METHODS = {
    "exact_shap": (
        "results/shap_global_importance.csv",
        "mean_absolute_shap",
    ),
    "permutation_importance": (
        "results/permutation_global_importance.csv",
        "mean_importance",
    ),
}

SEED_PAIRS = list(combinations(SPLIT_SEEDS, 2))


def summarize_stability(comparisons):
    """Summarize defined and undefined pairwise metrics."""

    records = []

    for model in MODEL_NAMES:
        for method in METHODS:
            group = comparisons.loc[
                (comparisons["model"] == model)
                & (comparisons["method"] == method)
            ]

            if len(group) != 10:
                raise RuntimeError(
                    f"Expected 10 pairs for {model}, {method}."
                )

            record = {
                "model": model,
                "method": method,
                "n_pairs": len(group),
                "boundary_tie_pair_count": int(
                    (
                        group["top_two_boundary_tie_a"]
                        | group["top_two_boundary_tie_b"]
                    ).sum()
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


def run_rq3_stability(smoke=False):
    """Compare feature rankings between retraining splits."""

    records = []

    for method, (filename, column) in METHODS.items():
        importance = pd.read_csv(filename)

        validate_input(
            importance,
            column,
            method,
        )

        for model in MODEL_NAMES:
            for seed_a, seed_b in SEED_PAIRS:
                # The smoke test checks the first pair only.
                if smoke and (
                    method != "exact_shap"
                    or model != MODEL_NAMES[0]
                    or (seed_a, seed_b) != SEED_PAIRS[0]
                ):
                    continue

                importance_a = get_importance(
                    importance,
                    model,
                    seed_a,
                    column,
                )

                importance_b = get_importance(
                    importance,
                    model,
                    seed_b,
                    column,
                )

                comparison = compare_rankings(
                    importance_a,
                    importance_b,
                )

                for metric in [
                    "spearman",
                    "top_two_jaccard",
                ]:
                    value = comparison[metric]

                    if np.isfinite(value) and not (
                        -1.0 - 1e-12 <= value <= 1.0 + 1e-12
                    ):
                        raise RuntimeError(
                            f"Invalid {metric}: "
                            f"{model}, {method}, "
                            f"{seed_a}-{seed_b}"
                        )

                records.append({
                    "model": model,
                    "method": method,
                    "split_seed_a": seed_a,
                    "split_seed_b": seed_b,
                    **comparison,
                })

                print(
                    f"PASS: {model}, {method}, "
                    f"{seed_a}-{seed_b}, "
                    f"Spearman={comparison['spearman']:.4f}, "
                    f"Jaccard="
                    f"{comparison['top_two_jaccard']:.4f}"
                )

    comparisons = pd.DataFrame(records)

    keys = [
        "model",
        "method",
        "split_seed_a",
        "split_seed_b",
    ]

    if comparisons.duplicated(keys).any():
        raise RuntimeError("Duplicate stability comparisons.")

    if smoke:
        if len(comparisons) != 1:
            raise RuntimeError("Unexpected smoke test count.")

        return comparisons, None

    expected = {
        (model, method, seed_a, seed_b)
        for model in MODEL_NAMES
        for method in METHODS
        for seed_a, seed_b in SEED_PAIRS
    }

    actual = set(
        comparisons[keys].itertuples(
            index=False,
            name=None,
        )
    )

    if actual != expected:
        raise RuntimeError(
            "Missing or unexpected stability comparisons."
        )

    if len(comparisons) != 60:
        raise RuntimeError("Expected 60 comparisons.")

    summary = summarize_stability(comparisons)

    if len(summary) != 6:
        raise RuntimeError("Expected six summary rows.")

    return comparisons, summary


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Test one split pair without saving.",
    )

    mode.add_argument(
        "--full",
        action="store_true",
        help="Run all stability comparisons.",
    )

    args = parser.parse_args()

    comparisons, summary = run_rq3_stability(
        smoke=args.smoke
    )

    if args.smoke:
        print("\nPASS: RQ3 smoke test completed.")
        print("Comparisons:", len(comparisons))
        print("No research results saved.")
        return

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    comparisons.to_csv(
        output / "rq3_stability_by_pair.csv",
        index=False,
        float_format="%.17g",
    )

    summary.to_csv(
        output / "rq3_stability_summary.csv",
        index=False,
        float_format="%.17g",
    )

    print("\nPASS: Full RQ3 stability analysis completed.")
    print("Pairwise comparisons:", len(comparisons))
    print("Model-method summaries:", len(summary))
    print("Research results saved in results/")


if __name__ == "__main__":
    main()
