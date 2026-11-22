"""Generate Figure 4: performance versus explanation stability."""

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

METHODS = (
    "exact_shap",
    "permutation_importance",
)


def main():
    data = pd.read_csv(
        "results/rq4_performance_stability_comparison.csv"
    )

    rq1 = pd.read_csv(
        "results/rq1_performance_summary.csv"
    )

    rq3 = pd.read_csv(
        "results/rq3_stability_summary.csv"
    )

    assert len(data) == 6
    assert not data.isna().any().any()

    assert not data.duplicated(
        ["model", "method"]
    ).any()

    assert set(data["model"]) == set(MODELS)
    assert set(data["method"]) == set(METHODS)

    assert (data["performance_splits"] == 5).all()
    assert (data["stability_pairs"] == 10).all()
    assert (data["spearman_defined"] == 10).all()
    assert (data["spearman_undefined"] == 0).all()

    assert (
        (data["mean_stability_spearman"] >= -1)
        & (data["mean_stability_spearman"] <= 1)
    ).all()

    # Independently check the RQ4 values against RQ1 and RQ3.
    for row in data.itertuples(index=False):
        performance = rq1.loc[
            rq1["model"] == row.model
        ]

        stability = rq3.loc[
            (rq3["model"] == row.model)
            & (rq3["method"] == row.method)
        ]

        assert len(performance) == 1
        assert len(stability) == 1

        assert np.isclose(
            row.mean_test_balanced_accuracy,
            performance["mean"].iloc[0],
        )

        assert np.isclose(
            row.mean_stability_spearman,
            stability["spearman_mean"].iloc[0],
        )

    print("PASS: All six RQ4 observations validated.")
    print("PASS: RQ4 values match RQ1 and RQ3 summaries.")

    fig, ax = plt.subplots(figsize=(11, 6.5))

    colors = plt.rcParams[
        "axes.prop_cycle"
    ].by_key()["color"]

    for model_index, (model, label) in enumerate(
        MODELS.items()
    ):
        rows = data.loc[data["model"] == model]

        assert len(rows) == 2

        shap = rows.loc[
            rows["method"] == "exact_shap"
        ].iloc[0]

        permutation = rows.loc[
            rows["method"] == "permutation_importance"
        ].iloc[0]

        x = float(shap["mean_test_balanced_accuracy"])

        assert np.isclose(
            x,
            permutation["mean_test_balanced_accuracy"],
        )

        shap_y = float(shap["mean_stability_spearman"])
        permutation_y = float(
            permutation["mean_stability_spearman"]
        )

        color = colors[model_index]

        # Connect the two explanation methods for this model.
        # This is not an uncertainty interval.
        ax.plot(
            [x, x],
            [permutation_y, shap_y],
            color=color,
            linewidth=2.5,
            alpha=0.65,
            zorder=2,
        )

        # Exact SHAP: circle.
        ax.scatter(
            x, shap_y,
            s=145,
            marker="o",
            color=color,
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
        )

        # Permutation importance: square.
        ax.scatter(
            x, permutation_y,
            s=135,
            marker="s",
            color=color,
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
        )

        ax.annotate(
            f"{shap_y:.3f}",
            (x, shap_y),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

        ax.annotate(
            f"{permutation_y:.3f}",
            (x, permutation_y),
            xytext=(0, -19),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

        ax.text(
            x,
            1.052,
            label,
            color=color,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title(
        "RQ4 — Predictive Performance Versus "
        "Explanation Stability",
        fontsize=16,
        pad=18,
    )

    ax.set_xlabel(
        "Mean held-out balanced accuracy (5 training splits)",
        fontsize=11,
        labelpad=12,
    )

    ax.set_ylabel(
        "Mean Spearman ranking stability "
        "(10 dependent split pairs)",
        fontsize=11,
        labelpad=12,
    )

    ax.set_xlim(0.749, 0.7635)
    ax.set_ylim(0.845, 1.08)

    ax.set_xticks(
        np.arange(0.750, 0.764, 0.002)
    )

    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

    legend_items = [
        Line2D(
            [0], [0],
            marker="o",
            color="black",
            linestyle="None",
            markersize=9,
            label="Exact SHAP",
        ),
        Line2D(
            [0], [0],
            marker="s",
            color="black",
            linestyle="None",
            markersize=9,
            label="Permutation importance",
        ),
    ]

    ax.legend(
        handles=legend_items,
        loc="lower left",
        frameon=True,
    )

    fig.text(
        0.5,
        0.025,
        "Points are descriptive means; lines connect methods "
        "within the same model. Both axes are cropped.\n"
        "Split-pair comparisons are dependent. "
        "No statistical or causal relationship is inferred.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.09, 1, 1))

    output = Path("figures")
    output.mkdir(exist_ok=True)

    for extension in ("png", "pdf"):
        path = output / (
            f"rq4_performance_vs_stability.{extension}"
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
