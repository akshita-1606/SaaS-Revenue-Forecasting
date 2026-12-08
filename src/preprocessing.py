"""Shared data loading, feature definitions, and leakage-safe preprocessing."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_generator import write_dataset


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "saas_subscription_data.csv"
TARGET = "next_month_revenue"
CATEGORICAL_FEATURES = ["subscription_plan"]
NUMERICAL_FEATURES = [
    "monthly_fee",
    "api_calls",
    "active_users",
    "total_seats",
    "seat_utilization",
    "support_tickets",
    "previous_month_revenue",
    "payment_delay_days",
]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
REQUIRED_COLUMNS = [
    "customer_id",
    "month",
    *FEATURES,
    TARGET,
]


def ensure_dataset(path: str | Path = DATA_PATH) -> Path:
    """Create the synthetic CSV on first run, or return the existing file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        write_dataset(dataset_path)
    return dataset_path


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the CSV, converting month strings to timestamps."""
    dataset_path = ensure_dataset(path)
    data = pd.read_csv(dataset_path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    if data[TARGET].isna().any():
        raise ValueError(f"Target column {TARGET!r} contains missing values.")
    data["month"] = pd.to_datetime(data["month"], errors="raise")
    return data


def make_preprocessor() -> ColumnTransformer:
    """Build imputers, one-hot encoding, and scaling to be fit on training rows only."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
