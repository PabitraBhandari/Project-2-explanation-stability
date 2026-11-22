"""Generate Figure 2: SHAP versus permutation ranking agreement."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
}

SEEDS = (42, 52, 62, 72, 82)

METRICS = [
    (
        "spearman",
        "spearman_mean",
        "A — Spearman Rank Correlation",
    ),
    (
        "top_two_jaccard",
        "top_two_jaccard_mean",
        "B — Top-Two Jaccard Similarity",
    ),
]


def main():
    details = pd.read_csv(
        "results/rq2_agreement_by_split.csv"
    )

    summary = pd.read_csv(
        "results/rq2_agreement_summary.csv"
    )

    assert len(details) == 15
    assert len(summary) == 3

    assert not details.duplicated(
        ["model", "split_seed"]
    ).any()

    assert details["spearman_defined"].all()
    assert details["jaccard_defined"].all()

    assert set(details["model"]) == set(MODELS)
    assert set(summary["model"]) == set(MODELS)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        sharey=True,
    )

    colors = plt.get_cmap("tab10").colors[:5]
    offsets = np.linspace(-0.24, 0.20, len(SEEDS))

    for ax, (metric, mean_column, title) in zip(
        axes, METRICS
    ):
        for model_index, (model, label) in enumerate(
            MODELS.items()
        ):
            rows = (
                details.loc[details["model"] == model]
                .sort_values("split_seed")
            )

            assert rows["split_seed"].tolist() == list(SEEDS)

            summary_rows = summary.loc[
                summary["model"] == model
            ]

            assert len(summary_rows) == 1
            assert int(summary_rows["n_splits"].iloc[0]) == 5

            values = rows[metric].to_numpy(dtype=float)
            recorded_mean = float(
                summary_rows[mean_column].iloc[0]
            )

            assert np.isfinite(values).all()
            lower_bound = -1 if metric == "spearman" else 0
            assert np.all((values >= lower_bound) & (values <= 1))
            assert np.isclose(
                values.mean(),
                recorded_mean,
                atol=1e-8,
            )

            # Plot each training split separately.
            for seed_index, seed in enumerate(SEEDS):
                ax.scatter(
                    model_index + offsets[seed_index],
                    values[seed_index],
                    s=60,
                    color=colors[seed_index],
                    alpha=0.9,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4,
                    label=(
                        f"Split {seed}"
                        if model_index == 0 else None
                    ),
                )

            # Show the observed range and mean.
            mean_x = model_index + 0.32

            ax.vlines(
                mean_x,
                values.min(),
                values.max(),
                color="black",
                linewidth=2,
                alpha=0.65,
                zorder=2,
            )

            ax.scatter(
                mean_x,
                recorded_mean,
                s=105,
                color="black",
                marker="D",
                zorder=5,
                label=(
                    "Mean"
                    if model_index == 0 else None
                ),
            )

            ax.annotate(
                f"{recorded_mean:.3f}",
                (mean_x, recorded_mean),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_title(title, fontsize=13, pad=14)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(
            [
                "Decision\nTree",
                "Random\nForest",
                "Logistic\nRegression",
            ]
        )

        ax.set_xlim(-0.43, 2.48)
        ax.set_ylim(0, 1.08)
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Ranking agreement score")

    fig.suptitle(
        "RQ2 — Agreement Between Exact SHAP and "
        "Permutation Importance",
        fontsize=17,
        y=0.98,
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=6,
        frameon=False,
        fontsize=10,
    )

    fig.text(
        0.5,
        0.015,
        "Colored points: splits; black diamonds: means. "
        "Vertical lines: observed ranges. "
        "Spearman range: -1 to 1; Jaccard: 0 to 1. "
        "Y-axis cropped at 0.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.14, 1, 0.92))

    output = Path("figures")
    output.mkdir(exist_ok=True)

    for extension in ("png", "pdf"):
        path = output / (
            f"rq2_explanation_agreement.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"PASS: Created {path}")

    plt.close(fig)

    print("PASS: All 15 RQ2 comparisons validated.")
    print("PASS: Summary means match split-level results.")


if __name__ == "__main__":
    main()
