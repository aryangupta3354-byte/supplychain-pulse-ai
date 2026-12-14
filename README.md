# SupplyChain Pulse AI

Retail Demand Forecasting & Inventory Intelligence

## Project Overview

SupplyChain Pulse AI is a portfolio project exploring retail sales analysis, time-series forecasting, and inventory planning using the Store Sales - Time Series Forecasting (Favorita) dataset.

The initial forecasting scope is Store 44 and the GROCERY I product family.

## Features

- Data cleaning and exploratory data analysis
- Store and product-family performance analysis
- SQL analysis using DuckDB
- Time-based feature engineering
- XGBoost demand forecasting
- Chronological holdout validation and baseline comparison
- Inventory safety-stock and reorder-point scenarios
- Interactive Streamlit dashboard for historical demand and inventory planning

## Model Evaluation

- Algorithm: XGBoost Regressor
- Target: Daily sales quantity (not monetary revenue)
- Validation: One-step chronological holdout
- WAPE: 13.29%

This metric applies only to Store 44 + GROCERY I and the stated one-step validation setup. It is not a guarantee of future performance. The recursive forecast experiment and one-step evaluation are different setups.

## Inventory Planning

The dashboard estimates safety stock and reorder points using historical rolling demand variability and configurable lead-time and service-level assumptions.

The dataset does not contain actual stock-on-hand, purchase orders, supplier lead-time history, or verified stockout events. Inventory outputs are scenario-based planning estimates, not live replenishment instructions. The normal-demand Z-score method is an approximation.

## Dataset

Source: Kaggle Store Sales - Time Series Forecasting.

https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data

Raw Kaggle files are not included. Download the dataset and place the required CSV files in `data/raw/` to reproduce the complete notebook workflow. The dashboard uses `data/processed/store44_grocery1_daily.csv`.

## Run the Dashboard

From the repository root:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Project Structure

```text
app/                 Streamlit dashboard
 data/processed/     Processed daily demand CSV
 models/              Saved XGBoost model and metadata
 notebooks/           Data audit, EDA, SQL and modeling notebook
 README.md
 requirements.txt
 .gitignore
```

## Limitations

- The initial model covers one store and one product family only.
- Validation uses one chronological holdout period; broader time-series backtesting is still needed.
- Future promotions were treated as known in the recursive forecasting experiment.
- The dashboard currently presents historical demand and inventory planning calculations; it does not load the saved model to generate new forecasts.
- Inventory calculations cannot replace decisions based on real stock and supplier data.

## Future Improvements

- Expand forecasting across more stores and product families.
- Add rolling-origin time-series backtesting.
- Integrate the saved model into the dashboard for forecast generation.
- Add actual inventory, procurement, and supplier lead-time data.
- Add automated tests and reusable source modules.
