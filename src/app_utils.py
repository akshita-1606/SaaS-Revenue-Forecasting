"""Shared dashboard setup, cached model access, and plotting helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from src.preprocessing import load_dataset
from src.train_model import save_models, train_models


ROOT = Path(__file__).resolve().parents[1]


def apply_styles() -> None:
    """Load the small local stylesheet when available."""
    stylesheet = ROOT / "assets" / "style.css"
    if stylesheet.exists():
        st.markdown(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_dataset():
    return load_dataset()


@st.cache_resource(show_spinner="Training regression models on the chronological split...")
def get_model_bundle():
    data = get_dataset()
    bundle = train_models(data)
    save_models(bundle["models"])
    bundle["predictions"].to_csv(
        ROOT / "data" / "sample_evaluation_predictions.csv",
        index=False,
    )
    return bundle


def plot_revenue_distribution(data):
    figure, axis = plt.subplots(figsize=(8, 4))
    sns.histplot(data=data, x="next_month_revenue", bins=30, kde=True, color="#4263eb", ax=axis)
    axis.set_xlabel("Next-month revenue ($)")
    axis.set_ylabel("Customer-month records")
    axis.set_title("Distribution of synthetic next-month revenue")
    figure.tight_layout()
    return figure


def plot_actual_vs_predicted(predictions, model_name: str):
    rows = predictions[predictions["Model"] == model_name]
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=rows, x="Actual", y="Predicted", alpha=0.65, color="#4263eb", ax=axis)
    lower = min(rows["Actual"].min(), rows["Predicted"].min())
    upper = max(rows["Actual"].max(), rows["Predicted"].max())
    axis.plot([lower, upper], [lower, upper], linestyle="--", color="#e8590c", label="Ideal prediction")
    axis.set_xlabel("Actual revenue ($)")
    axis.set_ylabel("Predicted revenue ($)")
    axis.set_title(f"Actual vs predicted — {model_name}")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_residuals(predictions, model_name: str):
    rows = predictions[predictions["Model"] == model_name].copy()
    rows["Residual"] = rows["Actual"] - rows["Predicted"]
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=rows, x="Predicted", y="Residual", alpha=0.65, color="#4263eb", ax=axis)
    axis.axhline(0, linestyle="--", color="#e8590c")
    axis.set_xlabel("Predicted revenue ($)")
    axis.set_ylabel("Residual: actual − predicted ($)")
    axis.set_title(f"Residual plot — {model_name}")
    figure.tight_layout()
    return figure
