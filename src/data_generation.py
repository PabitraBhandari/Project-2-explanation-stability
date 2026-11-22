"""Reproducible synthetic loan-approval data generator."""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "income",
    "loan_amount",
    "credit_history",
    "education",
    "self_employed",
]


def generate_loan_data(
    n: int = 700,
    seed: int = 42,
    intercept: float = -1.5,
) -> pd.DataFrame:
    """Generate the revised Project 1 synthetic dataset."""

    if n <= 0:
        raise ValueError("Dataset size must be positive.")

    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "income": rng.integers(20000, 130000, n),
        "loan_amount": rng.integers(1000, 55000, n),
        "credit_history": rng.choice(
            [0, 1], n, p=[0.28, 0.72]
        ),
        "education": rng.choice(
            ["Graduate", "Not Graduate"],
            n, p=[0.62, 0.38]
        ),
        "self_employed": rng.choice(
            ["Yes", "No"], n, p=[0.18, 0.82]
        ),
    })

    base = (
        1.2 * (df["credit_history"] == 1).astype(float)
        + 0.8 * (df["income"] > 45000).astype(float)
        + 0.6 * (df["loan_amount"] < 35000).astype(float)
        + 0.2 * (df["education"] == "Graduate").astype(float)
        - 0.3 * (df["self_employed"] == "Yes").astype(float)
    )

    noise = rng.normal(0, 0.55, n)

    score = intercept + base + noise

    probability = 1 / (1 + np.exp(-score))

    df["approved"] = (probability > 0.5).astype(int)

    return df
