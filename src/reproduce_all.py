"""Reproduce and verify all Project 2 research results.

Runs experiments in a temporary directory.
Never overwrites the repository's saved results.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from src.performance_evaluation import (
    evaluate_rq1,
    summarize_rq1,
)


ROOT = Path(__file__).resolve().parents[1]

RESULT_KEYS = {
    "rq1_performance_by_split.csv": [
        "model", "split_seed"
    ],
    "rq1_performance_summary.csv": [
        "model"
    ],
    "shap_local_attributions.csv": [
        "model", "split_seed", "evaluation_row"
    ],
    "shap_global_importance.csv": [
        "model", "split_seed", "feature"
    ],
    "permutation_global_importance.csv": [
        "model", "split_seed", "feature"
    ],
    "permutation_repeats.csv": [
        "model", "split_seed", "feature", "repeat"
    ],
    "rq2_agreement_by_split.csv": [
        "model", "split_seed"
    ],
    "rq2_agreement_summary.csv": [
        "model"
    ],
    "rq3_stability_by_pair.csv": [
        "model", "method",
        "split_seed_a", "split_seed_b"
    ],
    "rq3_stability_summary.csv": [
        "model", "method"
    ],
    "rq4_performance_stability_comparison.csv": [
        "model", "method"
    ],
}

RUNNERS = [
    ("Exact SHAP", "src.run_shap_experiment"),
    ("Permutation importance", "src.run_permutation_experiment"),
    ("RQ2 agreement", "src.run_rq2_agreement"),
    ("RQ3 stability", "src.run_rq3_stability"),
    ("RQ4 relationship", "src.run_rq4_relationship"),
]


def verify_file(original_path, reproduced_path, keys):
    """Compare original and reproduced numerical outputs."""

    if not original_path.is_file():
        raise FileNotFoundError(original_path)

    if not reproduced_path.is_file():
        raise FileNotFoundError(reproduced_path)

    original = pd.read_csv(original_path)
    reproduced = pd.read_csv(reproduced_path)

    if original.columns.tolist() != reproduced.columns.tolist():
        raise AssertionError(
            f"Column mismatch: {original_path.name}"
        )

    if len(original) != len(reproduced):
        raise AssertionError(
            f"Row-count mismatch: {original_path.name}"
        )

    original = (
        original.sort_values(keys).reset_index(drop=True)
    )
    reproduced = (
        reproduced.sort_values(keys).reset_index(drop=True)
    )

    assert_frame_equal(
        original,
        reproduced,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10,
    )

    return len(original)


def main():
    """Regenerate and validate the complete research workflow."""

    environment = os.environ.copy()

    environment["PYTHONPATH"] = (
        str(ROOT)
        + os.pathsep
        + environment.get("PYTHONPATH", "")
    )

    with tempfile.TemporaryDirectory(
        prefix="project2-reproduction-"
    ) as temporary:

        workdir = Path(temporary)
        output = workdir / "results"
        output.mkdir()

        print(
            "=== REGENERATING RESEARCH RESULTS ===",
            flush=True,
        )

        # RQ1 is available through Python functions.
        performance = evaluate_rq1()
        summary = summarize_rq1(performance)

        performance.to_csv(
            output / "rq1_performance_by_split.csv",
            index=False,
        )

        summary.to_csv(
            output / "rq1_performance_summary.csv",
            index=False,
        )

        print("PASS: RQ1 regenerated.", flush=True)

        # Execute all remaining experiments in the
        # isolated temporary working directory.
        for label, module in RUNNERS:

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    module,
                    "--full",
                ],
                cwd=workdir,
                env=environment,
                text=True,
                capture_output=True,
            )

            if result.returncode != 0:
                print(result.stdout)
                print(result.stderr)
                raise RuntimeError(
                    f"Reproduction failed: {label}"
                )

            print(
                f"PASS: {label} regenerated.",
                flush=True,
            )

        print(
            "\n=== VERIFYING REPRODUCED FILES ===",
            flush=True,
        )

        for filename, keys in RESULT_KEYS.items():

            count = verify_file(
                ROOT / "results" / filename,
                output / filename,
                keys,
            )

            print(
                f"PASS: {filename} ({count} rows)",
                flush=True,
            )

    print("\nPASS: All 11 research files reproduced.")
    print("PASS: Original results preserved.")
    print("PASS: Temporary files cleaned up.")

    print("\nEND-TO-END REPRODUCIBILITY VERIFIED.")


if __name__ == "__main__":
    main()
