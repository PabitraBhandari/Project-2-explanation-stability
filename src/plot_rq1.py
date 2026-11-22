"""Generate Figure 1: predictive performance across splits."""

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


def main():
    details = pd.read_csv(
        "results/rq1_performance_by_split.csv"
    )

    summary = pd.read_csv(
        "results/rq1_performance_summary.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    offsets = np.linspace(-0.18, 0.18, len(SEEDS))

    for index, (model, label) in enumerate(MODELS.items()):
        rows = (
            details[details["model"] == model]
            .set_index("split_seed")
            .reindex(SEEDS)
        )

        assert len(rows) == 5
        assert rows["balanced_accuracy"].notna().all()

        recorded = summary.loc[
            summary["model"] == model
        ]

        assert len(recorded) == 1

        mean = float(recorded["mean"].iloc[0])
        sd = float(recorded["std"].iloc[0])

        values = rows["balanced_accuracy"].to_numpy()

        assert np.isclose(values.mean(), mean)
        assert np.isclose(values.std(ddof=1), sd)

        ax.scatter(
            index + offsets,
            values,
            marker="o",
            s=40,
            alpha=0.65,
            label="Individual splits" if index == 0 else None,
        )

        ax.errorbar(
            index,
            mean,
            yerr=sd,
            marker="D",
            markersize=8,
            capsize=6,
            linewidth=2,
            label="Mean ± sample SD" if index == 0 else None,
        )

        ax.annotate(
            f"{mean:.3f}",
            (index, mean),
            xytext=(12, 9),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS.values())
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.65, 0.85)

    ax.set_title(
        "RQ1 — Predictive Performance Across Five Training Splits",
        pad=15,
    )

    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")

    fig.text(
        0.5, 0.01,
        "Each circle is one split-specific held-out test result. "
        "Error bars show sample SD. Y-axis cropped for detail.",
        ha="center",
        fontsize=8,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    output = Path("figures")
    output.mkdir(exist_ok=True)

    for extension in ("png", "pdf"):
        path = output / f"rq1_predictive_performance.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"PASS: Created {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
