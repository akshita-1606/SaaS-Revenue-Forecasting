import streamlit as st

from src.app_utils import apply_styles, get_dataset


st.set_page_config(page_title="Dataset Explorer | RevenueIQ", page_icon="🗂️", layout="wide")
apply_styles()
st.title("Dataset Explorer")
st.write("Filter and inspect the synthetic monthly SaaS subscription and usage data.")

data = get_dataset()
plans = ["All"] + sorted(data["subscription_plan"].dropna().unique().tolist())
selected_plan = st.selectbox("Subscription plan", plans)
months = sorted(data["month"].dt.strftime("%Y-%m").unique())
selected_months = st.multiselect("Months", months, default=months)
search = st.text_input("Search customer ID", placeholder="For example, CUST-0001")

filtered = data.copy()
if selected_plan != "All":
    filtered = filtered[filtered["subscription_plan"] == selected_plan]
if selected_months:
    filtered = filtered[filtered["month"].dt.strftime("%Y-%m").isin(selected_months)]
if search.strip():
    filtered = filtered[filtered["customer_id"].str.contains(search.strip(), case=False, na=False)]

st.caption(f"{len(filtered):,} matching customer-month records")
st.dataframe(filtered, use_container_width=True, hide_index=True)

left, right = st.columns([1, 1])
with left:
    st.subheader("Descriptive statistics")
    st.dataframe(filtered.describe(include="all").transpose(), use_container_width=True)
with right:
    st.subheader("Missing values")
    missing = filtered.isna().sum().rename("Missing values").to_frame()
    st.dataframe(missing, use_container_width=True)

st.download_button(
    "Download filtered data as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="saas_subscription_data_filtered.csv",
    mime="text/csv",
)
st.info("This project uses reproducible synthetic data; customer IDs are generated labels, not personal information.")
