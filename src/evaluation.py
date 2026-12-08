"""Metrics and model interpretation helpers."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Return standard regression metrics for a set of predictions."""
    mse = mean_squared_error(actual, predicted)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R²": float(r2_score(actual, predicted)),
    }


def coefficient_importance(pipeline, model_name: str) -> pd.DataFrame:
    """Get signed coefficients from Ridge or Lasso in transformed feature order."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": regressor.coef_,
            "Model": model_name,
        }
    ).sort_values("Importance", key=lambda values: values.abs(), ascending=False)


def svr_permutation_importance(pipeline, features, target) -> pd.DataFrame:
    """Estimate raw-feature importance by shuffling validation columns."""
    result = permutation_importance(
        pipeline,
        features,
        target,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {"Feature": features.columns, "Importance": result.importances_mean}
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
