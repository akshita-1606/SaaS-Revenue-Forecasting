import matplotlib.pyplot as plt
import streamlit as st

from src.app_utils import apply_styles, get_dataset, get_model_bundle, plot_revenue_distribution


st.set_page_config(
    page_title="RevenueIQ | SaaS Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()
st.sidebar.title("RevenueIQ")
st.sidebar.caption("SaaS forecasting workspace")
st.title("RevenueIQ – SaaS Forecasting Dashboard")
st.write(
    "Forecast next-month recurring revenue from subscription and product-usage "
    "signals. Explore the generated data, train regression models, and inspect "
    "their predictions."
)

with st.spinner("Preparing the dataset and training the models for this session..."):
    data = get_dataset()
    bundle = get_model_bundle()

first, second, third, fourth = st.columns(4)
first.metric("Customers", f"{data['customer_id'].nunique():,}")
second.metric("Average monthly revenue", f"${data['next_month_revenue'].mean():,.0f}")
third.metric("Average API calls", f"{data['api_calls'].mean():,.0f}")
fourth.metric("Average seat utilization", f"{data['seat_utilization'].mean():.1f}%")

left, right = st.columns([1.3, 1])
with left:
    st.subheader("Revenue distribution")
    figure = plot_revenue_distribution(data)
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)
with right:
    st.subheader("Recent sample records")
    st.dataframe(data.tail(12), use_container_width=True, hide_index=True)
    st.caption("The included dataset is synthetic and contains no customer personal information.")

st.subheader("Project objectives")
objective_columns = st.columns(3)
objective_columns[0].markdown("**Forecast**  \nEstimate a customer’s next-month recurring revenue from historical usage and billing signals.")
objective_columns[1].markdown("**Compare**  \nEvaluate Ridge, Lasso, and RBF Support Vector Regression using a chronological holdout.")
objective_columns[2].markdown("**Interpret**  \nExplore model coefficients and permutation importance without confusing association with causation.")

st.info(
    f"Best validation model: **{bundle['best_model']}** "
    f"(RMSE ${bundle['metrics'].set_index('Model').loc[bundle['best_model'], 'RMSE']:,.2f}). "
    "Use the navigation menu to explore the dataset, train models, and make a prediction."
)
