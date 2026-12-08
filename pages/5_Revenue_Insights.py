import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.app_utils import apply_styles, get_dataset, get_model_bundle


st.set_page_config(page_title="Revenue Insights | RevenueIQ", page_icon="💡", layout="wide")
apply_styles()
st.title("Revenue Insights")
st.write("Inspect learned model relationships and validation-set permutation importance.")

bundle = get_model_bundle()
model_name = st.selectbox("Interpretation view", list(bundle["feature_importance"]))
importance = bundle["feature_importance"][model_name].copy()
importance["Magnitude"] = importance["Importance"].abs()
importance = importance.sort_values("Magnitude", ascending=False).head(12).sort_values("Importance")

figure, axis = plt.subplots(figsize=(9, 5))
colors = ["#2f9e44" if value >= 0 else "#e8590c" for value in importance["Importance"]]
axis.barh(importance["Feature"], importance["Importance"], color=colors)
axis.set_title(f"Most influential features — {model_name}")
axis.set_xlabel("Coefficient (Ridge/Lasso) or RMSE importance change (SVR)")
figure.tight_layout()
st.pyplot(figure, use_container_width=True)
plt.close(figure)

if model_name == "Support Vector Regression":
    st.caption("Permutation importance estimates how much validation error changes when each input column is shuffled. Larger positive values indicate more useful predictive information for this model.")
else:
    st.caption("Positive coefficients indicate a positive modeled relationship after preprocessing; negative coefficients indicate a negative one. Lasso may shrink some coefficients to exactly zero.")

data = get_dataset()
st.subheader("Usage and revenue relationships")
correlations = data[["monthly_fee", "api_calls", "active_users", "total_seats", "seat_utilization", "support_tickets", "previous_month_revenue", "payment_delay_days", "next_month_revenue"]].corr(numeric_only=True)
figure, axis = plt.subplots(figsize=(10, 6))
sns.heatmap(correlations, cmap="vlag", center=0, annot=False, ax=axis)
axis.set_title("Feature correlation matrix")
figure.tight_layout()
st.pyplot(figure, use_container_width=True)
plt.close(figure)
st.warning("Correlation and model importance describe patterns in these data; neither proves that changing a feature will cause revenue to change.")
