"""Feature-ranking comparison metrics for Project 2."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.data_generation import FEATURE_COLUMNS


def _aligned_values(importance: pd.Series) -> np.ndarray:
    """Validate and align importance values by feature name."""

    if not isinstance(importance, pd.Series):
        raise TypeError("Importance must be a pandas Series.")

    if not importance.index.is_unique:
        raise ValueError("Duplicate feature names.")

    if (
        len(importance) != len(FEATURE_COLUMNS)
        or set(importance.index) != set(FEATURE_COLUMNS)
    ):
        raise ValueError(
            "Importance must contain exactly "
            "the five original features."
        )

    values = importance.reindex(
        FEATURE_COLUMNS
    ).to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Importance values must be finite.")

    return values


def rank_features(importance: pd.Series) -> pd.Series:
    """Assign average ranks, with rank 1 most important."""

    values = _aligned_values(importance)

    ranks = rankdata(
        -values,
        method="average",
    )

    return pd.Series(
        ranks,
        index=FEATURE_COLUMNS,
        name="rank",
    )


def _top_two(values: np.ndarray):
    """Return top-two features or None for boundary ties."""

    cutoff = sorted(values, reverse=True)[1]

    selected = np.flatnonzero(values >= cutoff)

    if len(selected) != 2:
        return None

    return frozenset(
        FEATURE_COLUMNS[i] for i in selected
    )


def compare_rankings(
    importance_a: pd.Series,
    importance_b: pd.Series,
) -> dict:
    """Compare rankings with Spearman and top-two Jaccard."""

    a = _aligned_values(importance_a)
    b = _aligned_values(importance_b)

    # Spearman is undefined if either vector is constant.
    constant_a = np.all(a == a[0])
    constant_b = np.all(b == b[0])

    if constant_a or constant_b:
        spearman = np.nan
    else:
        spearman = float(
            spearmanr(a, b).statistic
        )

    top_a = _top_two(a)
    top_b = _top_two(b)

    if top_a is None or top_b is None:
        jaccard = np.nan
    else:
        jaccard = (
            len(top_a & top_b)
            / len(top_a | top_b)
        )

    return {
        "spearman": spearman,
        "top_two_jaccard": jaccard,
        "spearman_defined": bool(
            np.isfinite(spearman)
        ),
        "jaccard_defined": bool(
            np.isfinite(jaccard)
        ),
        "top_two_boundary_tie_a": top_a is None,
        "top_two_boundary_tie_b": top_b is None,
        "tied_positions_a": int(
            len(a) - len(np.unique(a))
        ),
        "tied_positions_b": int(
            len(b) - len(np.unique(b))
        ),
    }
