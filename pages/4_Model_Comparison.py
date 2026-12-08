import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from src.app_utils import apply_styles, get_model_bundle


st.set_page_config(page_title="Model Comparison | RevenueIQ", page_icon="⚖️", layout="wide")
apply_styles()
st.title("Model Comparison")
st.write("All models use the same features and chronological holdout. No regression algorithm is best for every dataset.")

bundle = get_model_bundle()
metrics = bundle["metrics"]
st.dataframe(metrics.style.format({"MAE": "${:,.2f}", "MSE": "{:,.2f}", "RMSE": "${:,.2f}", "R²": "{:.3f}"}), use_container_width=True, hide_index=True)

metric_columns = st.columns(3)
for column, metric in zip(metric_columns, ["MAE", "RMSE", "R²"]):
    with column:
        figure, axis = plt.subplots(figsize=(5, 4))
        sns.barplot(data=metrics, x="Model", y=metric, color="#4263eb", ax=axis)
        axis.set_title(f"{metric} by model")
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

best_row = metrics.iloc[0]
st.info(f"{best_row['Model']} has the lowest validation RMSE (${best_row['RMSE']:,.2f}) on this synthetic holdout.")
st.markdown(
    "- **MAE:** average absolute prediction error in dollars.\n"
    "- **MSE:** average squared error; large misses receive greater penalty.\n"
    "- **RMSE:** square root of MSE, back in dollars and sensitive to large misses.\n"
    "- **R²:** compares the model with predicting the average target; higher is often better, but it is not an error measured in dollars."
)
