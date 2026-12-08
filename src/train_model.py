"""Chronological training and validation for the RevenueIQ regression models."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.evaluation import (
    coefficient_importance,
    regression_metrics,
    svr_permutation_importance,
)
from src.preprocessing import FEATURES, TARGET, make_preprocessor


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "trained_models" / "revenueiq_models.joblib"


def chronological_split(data: pd.DataFrame, test_months: int = 3):
    """Hold out the newest complete months so no future records enter training."""
    ordered = data.sort_values(["month", "customer_id"]).copy()
    ordered["month"] = pd.to_datetime(ordered["month"], errors="raise")
    unique_months = np.array(sorted(ordered["month"].unique()))
    if len(unique_months) < 3:
        raise ValueError("At least three distinct months are required for time-aware validation.")

    holdout_count = min(test_months, max(1, len(unique_months) // 5))
    cutoff_month = pd.Timestamp(unique_months[-holdout_count])
    train_mask = ordered["month"] < cutoff_month
    test_mask = ordered["month"] >= cutoff_month
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Could not create a non-empty chronological train/test split.")

    return (
        ordered.loc[train_mask].copy(),
        ordered.loc[test_mask].copy(),
        cutoff_month,
    )


def _make_models() -> dict[str, Pipeline]:
    return {
        "Ridge Regression": Pipeline(
            [("preprocessor", make_preprocessor()), ("regressor", Ridge(alpha=1.0))]
        ),
        "Lasso Regression": Pipeline(
            [
                ("preprocessor", make_preprocessor()),
                ("regressor", Lasso(alpha=0.025, max_iter=20_000)),
            ]
        ),
        "Support Vector Regression": Pipeline(
            [
                ("preprocessor", make_preprocessor()),
                ("regressor", SVR(kernel="rbf", C=30.0, epsilon=0.1)),
            ]
        ),
    }


def train_models(data: pd.DataFrame) -> dict:
    """Fit the three requested pipelines and evaluate on the newest months."""
    train_data, test_data, cutoff_month = chronological_split(data)
    x_train = train_data[FEATURES]
    y_train = train_data[TARGET]
    x_test = test_data[FEATURES]
    y_test = test_data[TARGET]

    models = _make_models()
    metric_rows = []
    prediction_rows = []
    fitted_predictions = {}

    for model_name, pipeline in models.items():
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        fitted_predictions[model_name] = predictions
        metric_rows.append({"Model": model_name, **regression_metrics(y_test, predictions)})
        prediction_rows.append(
            pd.DataFrame(
                {
                    "Model": model_name,
                    "customer_id": test_data["customer_id"].to_numpy(),
                    "month": test_data["month"].to_numpy(),
                    "Actual": y_test.to_numpy(),
                    "Predicted": predictions,
                }
            )
        )

    metrics = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    importance = {
        "Ridge Regression": coefficient_importance(models["Ridge Regression"], "Ridge Regression"),
        "Lasso Regression": coefficient_importance(models["Lasso Regression"], "Lasso Regression"),
        "Support Vector Regression": svr_permutation_importance(models["Support Vector Regression"], x_test, y_test),
    }

    return {
        "models": models,
        "metrics": metrics,
        "predictions": predictions,
        "feature_importance": importance,
        "best_model": str(metrics.iloc[0]["Model"]),
        "test_data": test_data,
        "cutoff_month": cutoff_month,
        "train_rows": len(train_data),
        "test_rows": len(test_data),
    }


def save_models(models: dict, path: str | Path = MODEL_PATH) -> Path:
    """Persist fitted pipelines so they can be reused outside the current run."""
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_path)
    return model_path
