# SupplyChain Pulse AI

Retail Demand Forecasting & Inventory Intelligence

## Project Overview

SupplyChain Pulse AI is a portfolio project exploring retail sales analysis, time-series forecasting, and inventory planning using the Kaggle Store Sales - Time Series Forecasting (Favorita) dataset.

The initial forecasting scope is **Store 44 × GROCERY I**. Sales are measured as product quantity, not monetary revenue.

## Features

- Data quality audit and exploratory data analysis
- Store and product-family performance analysis
- SQL analysis using DuckDB
- Time-based feature engineering
- Saved XGBoost regression model
- Recursive 7-, 14-, and 30-day demand forecasts
- User-controlled future promotion-count scenario
- Chronological holdout validation and baseline comparison
- Inventory safety-stock and reorder-point scenarios
- Streamlit dashboard with historical demand, forecasts, and inventory planning

## Model Evaluation

- Algorithm: XGBoost Regressor
- Target: Daily sales quantity
- Validation: One-step chronological holdout
- WAPE: **13.29%**

This metric applies only to Store 44 × GROCERY I under the stated one-step validation setup. It is not a guarantee of future performance and is not a measured error score for the dashboard's recursive multi-day forecasts.

The trained checkpoint is included at `models/xgboost_model.json`. The feature order in `models/model_metadata.json` matches the trained model.

## Forecasting Assumptions

The dashboard generates recursive forecasts for 7, 14, or 30 days. Each predicted day is fed back into the lag features for later forecast days.

The user enters a planned promotion count, and the dashboard applies that same count to each day in the selected forecast horizon. This is a scenario input, not an actual future promotion schedule. Forecast quality may change materially when the real promotion schedule differs.

## Inventory Planning

The dashboard estimates safety stock and reorder points using historical rolling demand variability and configurable lead-time and service-level assumptions.

The dataset does not contain actual stock-on-hand, purchase orders, supplier lead-time history, or verified stockout events. Inventory outputs are scenario-based planning estimates, not live replenishment instructions. The Z-score calculation uses a normal-demand approximation and fixed lead-time assumption. The user may optionally enter current stock for a scenario comparison.

## Dataset

Source: [Kaggle - Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data).

Raw Kaggle files are not included. Download the dataset and place its CSV files in `data/raw/` to reproduce the complete notebook workflow.

The dashboard uses the processed Store 44 × GROCERY I daily series at `data/processed/store44_grocery1_daily.csv.gz`. It includes the full available training period (2013-01-01 to 2017-08-15) and the `onpromotion` feature.

## Run the Dashboard

From the repository root:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Notebook

The 45-cell notebook is stored as a gzip-compressed file to reduce repository size. Restore it with:

```bash
python notebooks/restore_notebook.py
```

Then open `notebooks/01_Data_Audit_EDA.ipynb` in Jupyter or upload it to Google Colab. Saved cell outputs were cleared; the code and markdown cells are retained. Download the Kaggle dataset before running the full workflow.

## Repository Structure

```text
app/
  streamlit_app.py
data/
  processed/
    store44_grocery1_daily.csv.gz
models/
  xgboost_model.json
  model_metadata.json
notebooks/
  01_Data_Audit_EDA.ipynb.gz
  restore_notebook.py
.gitignore
README.md
requirements.txt
```

## Limitations

- The initial model covers one store and one product family only.
- Validation uses one chronological holdout period; broader rolling-origin backtesting is still needed.
- The dashboard applies one user-entered promotion count to every future day; it does not ingest a real promotion calendar.
- The 13.29% WAPE is from one-step validation and should not be presented as recursive multi-day forecast accuracy.
- Inventory calculations cannot replace decisions based on real stock, purchasing, and supplier data.
- Model feature importance indicates how the model used features; it does not establish causation.

## Future Improvements

- Expand forecasting across more stores and product families.
- Add rolling-origin time-series backtesting for the recursive forecast.
- Integrate daily future promotion schedules.
- Integrate actual inventory, procurement, and supplier lead-time data.
- Add automated tests and reusable source modules.
