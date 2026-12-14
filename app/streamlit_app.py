import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="SupplyChain Pulse AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SupplyChain Pulse AI")
st.subheader("Retail Demand Forecasting & Inventory Intelligence")

DATA_PATH = "data/processed/store44_grocery1_daily.csv.gz"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return data.sort_values("date")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found. Check the data/processed folder.")
    st.stop()

st.sidebar.header("Inventory Planning")

lead_time = st.sidebar.slider(
    "Supplier Lead Time (Days)", 1, 30, 7
)

service_level = st.sidebar.selectbox(
    "Target Service Level",
    ["90%", "95%", "99%"],
    index=1
)

z_scores = {
    "90%": 1.282,
    "95%": 1.645,
    "99%": 2.326
}

rolling_demand = df["sales"].rolling(lead_time).sum().dropna()
avg_lead_demand = rolling_demand.mean()
demand_variability = rolling_demand.std()
safety_stock = z_scores[service_level] * demand_variability
reorder_point = avg_lead_demand + safety_stock

total_sales = df["sales"].sum()
avg_daily = df["sales"].mean()

col1, col2, col3 = st.columns(3)
col1.metric("Total Sales Quantity", f"{total_sales:,.0f}")
col2.metric("Average Daily Demand", f"{avg_daily:,.0f}")
col3.metric("Historical Days", f"{len(df):,}")

st.divider()
st.header("📈 Historical Demand Analysis")

fig = px.line(
    df,
    x="date",
    y="sales",
    title="Daily Sales Quantity — Store 44, GROCERY I",
    labels={"date": "Date", "sales": "Sales Quantity"}
)
st.plotly_chart(fig, use_container_width=True)

monthly = (
    df.set_index("date")["sales"]
    .resample("ME")
    .sum()
    .reset_index()
)

monthly_fig = px.bar(
    monthly,
    x="date",
    y="sales",
    title="Monthly Sales Quantity",
    labels={"date": "Month", "sales": "Sales Quantity"}
)
st.plotly_chart(monthly_fig, use_container_width=True)

st.divider()
st.header("📦 Inventory Reorder Recommendation")

c1, c2, c3 = st.columns(3)
c1.metric("Average Lead-Time Demand", f"{avg_lead_demand:,.0f}")
c2.metric("Safety Stock", f"{safety_stock:,.0f}")
c3.metric("Reorder Point", f"{reorder_point:,.0f}")

st.info(
    f"Under the selected assumptions, consider placing a replenishment "
    f"order when inventory reaches approximately {reorder_point:,.0f} units."
)

st.caption(
    "This is a planning estimate, not a live inventory recommendation. "
    "Actual stock-on-hand, supplier lead-time variability and procurement "
    "data are not available in the dataset."
)

st.divider()
st.header("🤖 XGBoost Model Evaluation")
st.metric("WAPE — One-step Validation", "13.29%")
st.caption(
    "These are one-step chronological holdout validation metrics for "
    "the model with the New Year feature. They are not live forecast accuracy "
    "or a guarantee of future performance."
)

st.divider()
st.caption("SupplyChain Pulse AI | Portfolio Project | Store 44 — GROCERY I")
