import pandas as pd
import streamlit as st

from src.app_utils import apply_styles, get_model_bundle
from src.preprocessing import FEATURES


st.set_page_config(page_title="Revenue Prediction | RevenueIQ", page_icon="🔮", layout="wide")
apply_styles()
st.title("Revenue Prediction")
st.write("Enter one customer’s current subscription and usage details. The trained pipeline handles missing-value preprocessing and encoding.")

bundle = get_model_bundle()
with st.form("prediction_form"):
    left, middle, right = st.columns(3)
    with left:
        plan = st.selectbox("Subscription plan", ["Starter", "Growth", "Business", "Enterprise"])
        monthly_fee = st.number_input("Monthly fee ($)", min_value=0.0, value=799.0, step=25.0)
        api_calls = st.number_input("API calls this month", min_value=0, value=25000, step=1000)
    with middle:
        active_users = st.number_input("Active users", min_value=0, value=8, step=1)
        total_seats = st.number_input("Total seats", min_value=1, value=12, step=1)
        seat_utilization = st.number_input("Seat utilization (%)", min_value=0.0, max_value=100.0, value=68.0, step=1.0)
    with right:
        support_tickets = st.number_input("Support tickets", min_value=0, value=3, step=1)
        previous_revenue = st.number_input("Previous month's revenue ($)", min_value=0.0, value=760.0, step=25.0)
        payment_delay = st.number_input("Payment delay (days)", min_value=0, max_value=365, value=2, step=1)
    selected_model = st.selectbox("Prediction model", list(bundle["models"]), index=list(bundle["models"]).index(bundle["best_model"]))
    submitted = st.form_submit_button("Predict next-month revenue", type="primary")

if submitted:
    if active_users > total_seats:
        st.error("Active users cannot be greater than total seats.")
    elif total_seats <= 0 or monthly_fee < 0 or previous_revenue < 0:
        st.error("Seats must be positive, and revenue/fee values cannot be negative.")
    else:
        input_row = {
            "subscription_plan": plan,
            "monthly_fee": monthly_fee,
            "api_calls": api_calls,
            "active_users": active_users,
            "total_seats": total_seats,
            "seat_utilization": seat_utilization,
            "support_tickets": support_tickets,
            "previous_month_revenue": previous_revenue,
            "payment_delay_days": payment_delay,
        }
        prediction = float(
            bundle["models"][selected_model].predict(
                pd.DataFrame([input_row], columns=FEATURES)
            )[0]
        )
        delta = prediction - previous_revenue
        percentage = (delta / previous_revenue * 100) if previous_revenue else None
        st.metric("Predicted next-month MRR", f"${prediction:,.2f}", f"${delta:,.2f} vs previous month")
        if percentage is not None:
            st.caption(f"Estimated change: {percentage:+.1f}% compared with the previous month.")
        if delta > 0:
            st.success("The model estimates an increase compared with the previous month's revenue.")
        elif delta < 0:
            st.warning("The model estimates a decrease compared with the previous month's revenue.")
        else:
            st.info("The model estimates revenue close to the previous month's level.")
        st.caption("This is a model estimate from synthetic training data, not a financial guarantee or causal conclusion.")
