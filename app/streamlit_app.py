from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBRegressor


# ---------------------------------------------------------------------
# Page configuration and paths
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="SupplyChain Pulse AI",
    page_icon="📦",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "processed" / "store44_grocery1_daily.csv.gz"
MODEL_PATH = ROOT_DIR / "models" / "xgboost_model.json"

# Keep this order identical to the feature order used when model_v2 was trained.
MODEL_FEATURES = [
    "year",
    "month",
    "day",
    "day_of_week",
    "is_weekend",
    "onpromotion",
    "lag_1",
    "lag_7",
    "lag_30",
    "is_new_year",
]

Z_SCORES = {"90%": 1.282, "95%": 1.645, "99%": 2.326}


# ---------------------------------------------------------------------
# Data and model loading
# ---------------------------------------------------------------------
@st.cache_data
def load_history(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["date"])
    required_columns = {"date", "sales", "onpromotion"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Processed dataset is missing columns: {sorted(missing)}")
    data = data.sort_values("date").reset_index(drop=True)
    if data[["date", "sales", "onpromotion"]].isna().any().any():
        raise ValueError("Processed dataset contains missing date, sales, or promotion values.")
    if len(data) < 30:
        raise ValueError("At least 30 days of history are required for lag features.")
    return data


@st.cache_resource
def load_model(path: str) -> XGBRegressor:
    model = XGBRegressor()
    model.load_model(path)
    saved_feature_names = model.get_booster().feature_names
    if saved_feature_names != MODEL_FEATURES:
        raise ValueError(
            "Model feature order does not match dashboard feature order. "
            f"Model: {saved_feature_names}; dashboard: {MODEL_FEATURES}"
        )
    return model


# ---------------------------------------------------------------------
# Recursive multi-step forecasting
# ---------------------------------------------------------------------
def make_recursive_forecast(
    history: pd.DataFrame,
    model: XGBRegressor,
    horizon_days: int,
    planned_promotion_count: int,
) -> pd.DataFrame:
    sales_history = history["sales"].astype(float).tolist()
    last_observed_date = pd.Timestamp(history["date"].max())
    forecast_rows = []

    for step in range(1, horizon_days + 1):
        forecast_date = last_observed_date + pd.Timedelta(days=step)

        features = {
            "year": forecast_date.year,
            "month": forecast_date.month,
            "day": forecast_date.day,
            "day_of_week": forecast_date.dayofweek,
            "is_weekend": int(forecast_date.dayofweek >= 5),
            "onpromotion": int(planned_promotion_count),
            "lag_1": sales_history[-1],
            "lag_7": sales_history[-7],
            "lag_30": sales_history[-30],
            "is_new_year": int(
                forecast_date.month == 1 and forecast_date.day == 1
            ),
        }

        model_input = pd.DataFrame([features], columns=MODEL_FEATURES)
        prediction = float(model.predict(model_input)[0])

        # Sales quantity cannot be negative.
        prediction = max(0.0, prediction)

        forecast_rows.append(
            {"date": forecast_date, "predicted_sales": prediction}
        )
        # Recursive forecasting: predicted demand becomes future lag input.
        sales_history.append(prediction)

    return pd.DataFrame(forecast_rows)


st.title("📦 SupplyChain Pulse AI")
st.caption("Retail Demand Forecasting & Inventory Intelligence")
st.markdown(
    "**Forecasting scope:** Store 44 × GROCERY I  ·  "
    "Target: daily sales quantity (units)"
)

# Fail clearly rather than rendering a partial or misleading dashboard.
try:
    history = load_history(str(DATA_PATH))
    model = load_model(str(MODEL_PATH))
except FileNotFoundError as exc:
    st.error(f"Required project file was not found: {exc.filename or exc}")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load dashboard data or model: {exc}")
    st.stop()


# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------
st.sidebar.header("Forecast Controls")
horizon_days = st.sidebar.select_slider(
    "Forecast horizon (days)",
    options=[7, 14, 30],
    value=14,
)

recent_promotion_average = float(history["onpromotion"].tail(30).mean())
promotion_default = int(round(recent_promotion_average))
promotion_max = max(202, int(history["onpromotion"].max()))

planned_promotion_count = st.sidebar.slider(
    "Planned promotion count per day",
    min_value=0,
    max_value=promotion_max,
    value=min(promotion_default, promotion_max),
    help=(
        "The same promotion count is assumed for every future day. "
        "Replace this with the actual planned daily promotion schedule when available."
    ),
)

st.sidebar.divider()
st.sidebar.header("Inventory Planning")
lead_time = st.sidebar.slider(
    "Supplier lead time (days)",
    min_value=1,
    max_value=30,
    value=7,
)
service_level = st.sidebar.selectbox(
    "Target service level",
    options=["90%", "95%", "99%"],
    index=1,
)

show_stock_input = st.sidebar.checkbox(
    "Compare with my current stock",
    value=False,
)
current_stock = None
if show_stock_input:
    current_stock = st.sidebar.number_input(
        "Current stock on hand (units)",
        min_value=0,
        max_value=10_000_000,
        value=0,
        step=1000,
    )


# ---------------------------------------------------------------------
# Forecast calculation
# ---------------------------------------------------------------------
forecast = make_recursive_forecast(
    history=history,
    model=model,
    horizon_days=horizon_days,
    planned_promotion_count=planned_promotion_count,
)

forecast_total = float(forecast["predicted_sales"].sum())
forecast_average = float(forecast["predicted_sales"].mean())
forecast_end = forecast["date"].max()


# ---------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------
total_historical_sales = float(history["sales"].sum())
average_daily_demand = float(history["sales"].mean())
last_historical_date = pd.Timestamp(history["date"].max())

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Historical sales quantity", f"{total_historical_sales:,.0f}")
kpi2.metric("Average daily demand", f"{average_daily_demand:,.0f}")
kpi3.metric(f"Next {horizon_days}-day forecast", f"{forecast_total:,.0f}")
kpi4.metric("Forecast daily average", f"{forecast_average:,.0f}")

st.caption(
    f"Historical data: {pd.Timestamp(history['date'].min()).date()} to "
    f"{last_historical_date.date()}  ·  Forecast: "
    f"{(last_historical_date + pd.Timedelta(days=1)).date()} to {forecast_end.date()}"
)


# ---------------------------------------------------------------------
# Demand history and forecast chart
# ---------------------------------------------------------------------
st.divider()
st.header("📈 Demand History & AI Forecast")

chart_history = history.tail(180)[["date", "sales"]].copy()
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=chart_history["date"],
        y=chart_history["sales"],
        mode="lines",
        name="Historical sales",
    )
)
fig.add_trace(
    go.Scatter(
        x=forecast["date"],
        y=forecast["predicted_sales"],
        mode="lines+markers",
        name="XGBoost forecast",
        line={"dash": "dash"},
    )
)
# Forecast boundary: separate line and annotation to avoid
# Plotly datetime annotation arithmetic errors.
forecast_boundary = last_historical_date.to_pydatetime()

fig.add_vline(
    x=forecast_boundary,
    line_dash="dot",
)

fig.add_annotation(
    x=forecast_boundary,
    y=1,
    xref="x",
    yref="paper",
    text="Forecast starts",
    showarrow=False,
    yanchor="bottom",
)
fig.update_layout(
    title="Daily sales quantity — Store 44, GROCERY I",
    xaxis_title="Date",
    yaxis_title="Sales quantity (units)",
    hovermode="x unified",
    legend_title="Series",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Forecast values")
forecast_display = forecast.copy()
forecast_display["predicted_sales"] = forecast_display["predicted_sales"].round(0).astype(int)
forecast_display = forecast_display.rename(
    columns={"date": "Date", "predicted_sales": "Predicted sales (units)"}
)
st.dataframe(forecast_display, use_container_width=True, hide_index=True)

st.info(
    f"This is a recursive {horizon_days}-day forecast. For this scenario, "
    f"the model assumes {planned_promotion_count} promoted items per day "
    "throughout the forecast horizon. Predicted demand is fed back into later lag features."
)


# ---------------------------------------------------------------------
# Inventory planning
# ---------------------------------------------------------------------
st.divider()
st.header("📦 Inventory Reorder Planning")

rolling_lead_time_demand = (
    history["sales"].rolling(window=lead_time).sum().dropna()
)
average_lead_time_demand = float(rolling_lead_time_demand.mean())
lead_time_demand_std = float(rolling_lead_time_demand.std())
safety_stock = Z_SCORES[service_level] * lead_time_demand_std
reorder_point = average_lead_time_demand + safety_stock

inv1, inv2, inv3 = st.columns(3)
inv1.metric("Average lead-time demand", f"{average_lead_time_demand:,.0f} units")
inv2.metric("Estimated safety stock", f"{safety_stock:,.0f} units")
inv3.metric("Estimated reorder point", f"{reorder_point:,.0f} units")

if current_stock is not None:
    if current_stock <= reorder_point:
        st.warning(
            f"Entered stock ({current_stock:,.0f} units) is at or below "
            f"the scenario reorder point ({reorder_point:,.0f} units)."
        )
    else:
        st.success(
            f"Entered stock ({current_stock:,.0f} units) is above "
            f"the scenario reorder point ({reorder_point:,.0f} units)."
        )

st.caption(
    "Inventory values are scenario estimates based on historical rolling demand "
    "and a normal-demand Z-score approximation. Actual stock-on-hand, purchase orders, "
    "supplier lead-time history, and stockout records are not provided by this dataset. "
    "Do not treat this as an automated purchasing instruction."
)


# ---------------------------------------------------------------------
# Model evaluation context
# ---------------------------------------------------------------------
st.divider()
st.header("🤖 Model Evaluation Context")
st.metric("WAPE — one-step holdout validation", "13.29%")
st.caption(
    "The 13.29% WAPE is from one-step chronological holdout validation for "
    "Store 44 × GROCERY I. It is not a measured error score for this live recursive "
    "forecast horizon, and it is not a guarantee of future performance."
)

st.caption(
    "SupplyChain Pulse AI | XGBoost | Store 44 — GROCERY I"
)
