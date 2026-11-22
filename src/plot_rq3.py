"""Generate Figure 3: explanation stability across training splits."""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


MODELS = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
}

METHODS = {
    "exact_shap": "Exact SHAP",
    "permutation_importance": "Permutation importance",
}

SEEDS = (42, 52, 62, 72, 82)

METRICS = [
    ("spearman", "spearman_mean",
     "A — Spearman Rank Stability"),
    ("top_two_jaccard", "top_two_jaccard_mean",
     "B — Top-Two Jaccard Stability"),
]


def main():
    details = pd.read_csv(
        "results/rq3_stability_by_pair.csv"
    )

    summary = pd.read_csv(
        "results/rq3_stability_summary.csv"
    )

    assert len(details) == 60
    assert len(summary) == 6

    assert set(details["model"]) == set(MODELS)
    assert set(details["method"]) == set(METHODS)

    assert details["spearman_defined"].all()
    assert details["jaccard_defined"].all()

    assert not details[
        ["top_two_boundary_tie_a", "top_two_boundary_tie_b"]
    ].to_numpy().any()

    assert not details.duplicated(
        ["model", "method", "split_seed_a", "split_seed_b"]
    ).any()

    expected_pairs = set(combinations(SEEDS, 2))

    # Validate each of the six model-method combinations.
    for model in MODELS:
        for method in METHODS:
            rows = details.loc[
                (details["model"] == model)
                & (details["method"] == method)
            ]

            recorded = summary.loc[
                (summary["model"] == model)
                & (summary["method"] == method)
            ]

            assert len(rows) == 10
            assert len(recorded) == 1

            observed_pairs = set(
                zip(
                    rows["split_seed_a"],
                    rows["split_seed_b"],
                )
            )

            assert observed_pairs == expected_pairs
            assert int(recorded["n_pairs"].iloc[0]) == 10

            for metric, mean_column, _ in METRICS:
                values = rows[metric].to_numpy(dtype=float)

                lower = -1 if metric == "spearman" else 0

                assert np.isfinite(values).all()
                assert np.all(
                    (values >= lower) & (values <= 1)
                )

                stem = (
                    "spearman"
                    if metric == "spearman"
                    else "top_two_jaccard"
                )

                assert np.isclose(
                    values.mean(),
                    float(recorded[mean_column].iloc[0]),
                    atol=1e-9,
                )

                assert np.isclose(
                    values.min(),
                    float(recorded[f"{stem}_min"].iloc[0]),
                    atol=1e-9,
                )

                assert np.isclose(
                    values.max(),
                    float(recorded[f"{stem}_max"].iloc[0]),
                    atol=1e-9,
                )

    print("PASS: All 60 split-pair comparisons validated.")
    print("PASS: All six summary rows match raw results.")

    # Use a consistent color for each explanation method.
    colors = {
        "exact_shap": "tab:blue",
        "permutation_importance": "tab:orange",
    }

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6), sharey=True
    )

    offsets = np.linspace(-0.12, 0.045, 10)

    for ax, (metric, mean_column, title) in zip(
        axes, METRICS
    ):
        for model_index, model in enumerate(MODELS):
            for method_index, method in enumerate(METHODS):
                rows = details.loc[
                    (details["model"] == model)
                    & (details["method"] == method)
                ].sort_values(
                    ["split_seed_a", "split_seed_b"]
                )

                values = rows[metric].to_numpy(dtype=float)

                recorded = summary.loc[
                    (summary["model"] == model)
                    & (summary["method"] == method)
                ]

                mean = float(
                    recorded[mean_column].iloc[0]
                )

                center = model_index + (
                    -0.21 if method_index == 0 else 0.21
                )

                # Ten individual split-pair scores.
                ax.scatter(
                    center + offsets,
                    values,
                    s=34,
                    color=colors[method],
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=4,
                )

                # Mean and observed minimum-maximum range.
                mean_x = center + 0.12

                ax.vlines(
                    mean_x,
                    values.min(),
                    values.max(),
                    color="black",
                    alpha=0.65,
                    linewidth=1.8,
                    zorder=2,
                )

                ax.scatter(
                    mean_x,
                    mean,
                    marker="D",
                    s=70,
                    color="black",
                    zorder=5,
                )

                ax.annotate(
                    f"{mean:.3f}",
                    (mean_x, mean),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                )

        ax.set_title(title, fontsize=13, pad=15)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(
            [
                "Decision\nTree",
                "Random\nForest",
                "Logistic\nRegression",
            ]
        )

        ax.set_xlim(-0.48, 2.52)
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Ranking stability score")

    fig.suptitle(
        "RQ3 — Explanation Stability Across Training Splits",
        fontsize=17,
        y=0.98,
    )

    legend_items = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            color=colors["exact_shap"],
            markersize=8,
            label="Exact SHAP",
        ),
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            color=colors["permutation_importance"],
            markersize=8,
            label="Permutation importance",
        ),
        Line2D(
            [0], [0],
            marker="D",
            linestyle="-",
            color="black",
            markersize=7,
            label="Mean and observed range",
        ),
    ]

    fig.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.09),
        ncol=3,
        frameon=False,
        fontsize=10,
    )

    fig.text(
        0.5,
        0.022,
        "Each circle represents one of 10 dependent split-pair "
        "comparisons per model and method.\n"
        "Spearman theoretically ranges from -1 to 1; "
        "Jaccard ranges from 0 to 1. "
        "The displayed Y-axis starts at 0.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.17, 1, 0.91))

    output = Path("figures")
    output.mkdir(exist_ok=True)

    for extension in ("png", "pdf"):
        path = output / (
            f"rq3_explanation_stability.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"PASS: Created {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
