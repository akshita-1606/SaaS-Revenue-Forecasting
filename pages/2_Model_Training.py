import matplotlib.pyplot as plt
import streamlit as st

from src.app_utils import (
    apply_styles,
    get_model_bundle,
    plot_actual_vs_predicted,
    plot_residuals,
)


st.set_page_config(page_title="Model Training | RevenueIQ", page_icon="🧪", layout="wide")
apply_styles()
st.title("Model Training & Validation")
st.write(
    "The newest three complete months are held out for validation. All customer rows "
    "from a month stay together, so no later month is used to train an earlier forecast."
)

if st.button("Retrain models", type="primary"):
    get_model_bundle.clear()
    st.rerun()

bundle = get_model_bundle()
st.caption(
    f"Training records: {bundle['train_rows']:,} · Validation records: {bundle['test_rows']:,} · "
    f"Validation begins: {bundle['cutoff_month']:%Y-%m}"
)
st.subheader("Validation metrics")
st.dataframe(bundle["metrics"].style.format({"MAE": "${:,.2f}", "MSE": "{:,.2f}", "RMSE": "${:,.2f}", "R²": "{:.3f}"}), use_container_width=True, hide_index=True)
st.success(f"Lowest validation RMSE: {bundle['best_model']}")

model_name = st.selectbox("Inspect model", list(bundle["models"]))
left, right = st.columns(2)
with left:
    figure = plot_actual_vs_predicted(bundle["predictions"], model_name)
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)
with right:
    figure = plot_residuals(bundle["predictions"], model_name)
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

st.caption("MAE and RMSE are in revenue units (dollars here); lower is usually better. R² describes fit, but can be negative on a difficult holdout.")
