"""Classification pipelines for Project 2."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


MODEL_SEED = 31415

MODEL_NAMES = (
    "decision_tree",
    "random_forest",
    "logistic_regression",
)


def create_preprocessor() -> ColumnTransformer:
    """Create unfitted preprocessing for original features."""

    return ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            ["income", "loan_amount"],
        ),
        (
            "binary",
            "passthrough",
            ["credit_history"],
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["education", "self_employed"],
        ),
    ])


def create_model_pipeline(model_name: str) -> Pipeline:
    """Build a fresh, unfitted classification pipeline."""

    if model_name == "decision_tree":
        classifier = DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=5,
            random_state=MODEL_SEED,
        )

    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            random_state=MODEL_SEED,
            n_jobs=1,
        )

    elif model_name == "logistic_regression":
        classifier = LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Expected one of {MODEL_NAMES}"
        )

    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier),
    ])
