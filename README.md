# Time Series Forecasting System

End-to-end sales forecasting system built for a Data Science case study.

The project forecasts the next **8 weeks of sales for each state** using historical weekly sales data from Excel. It includes data cleaning, feature engineering, multiple forecasting models, automatic model selection, Excel reporting, and a REST API for serving predictions.

## Business Objective

Forecast future sales at the state level so that business teams can plan demand, inventory, and operations using a repeatable forecasting pipeline.

The assignment required the solution to:

- Handle missing dates and missing values
- Capture seasonality and trend
- Train and compare multiple forecasting algorithms
- Automatically select the best model
- Serve predictions through an API
- Work like a real backend forecasting service

## Dataset

Input file:

- `Forecasting Case- Study.xlsx`

Main columns:

- `State`
- `Date`
- `Total`
- `Category`

The dataset contains weekly beverage sales for 43 states. During preprocessing, mixed date formats are normalized into a clean weekly time series.

## Models Implemented

The system is structured around the required model families:

- SARIMA
- Prophet
- XGBoost with lag features
- LSTM

For each state, the pipeline trains and compares the available model implementations, evaluates them on a time-series validation split, and selects the best model using validation MAPE.

## Feature Engineering

The pipeline creates time-series and calendar features such as:

- Lag features: `t-1`, `t-7`, `t-30`
- Rolling mean and rolling standard deviation
- Week of year
- Day of week
- Month and year
- Holiday flag
- Time index for trend learning

The validation split uses the last 8 historical weeks, so future data is not leaked into training.

## Project Structure

```text
.
├── src/
│   ├── data.py          # Data loading, date cleaning, weekly panel creation
│   ├── features.py      # Lag, rolling, calendar, and holiday features
│   ├── models.py        # SARIMA, Prophet, XGBoost, and LSTM model wrappers
│   ├── pipeline.py      # Training, validation, model selection, forecasting
│   └── api.py           # FastAPI app for serving forecasts
├── run_forecast.py      # Runs full forecasting pipeline and creates outputs
├── serve_api.py         # Lightweight local REST API demo
├── requirements.txt     # Python dependencies
├── outputs/
│   ├── forecast_results.xlsx
│   ├── forecasts.csv
│   └── model_metrics.csv
└── model_artifacts/
    └── forecast_service.pkl
```

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the forecasting pipeline:

```bash
python run_forecast.py
```

This generates:

- `outputs/forecast_results.xlsx`
- `outputs/forecasts.csv`
- `outputs/model_metrics.csv`
- `model_artifacts/forecast_service.pkl`

## Run the API

Production FastAPI service:

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Dependency-free local demo service:

```bash
python serve_api.py
```

Example endpoints:

```text
GET /health
GET /states
GET /forecast/California
GET /forecast/California?weeks=4
GET /metrics
```

Example forecast response:

```json
{
  "state": "California",
  "selected_model": "Prophet",
  "validation_mape": 3.1553,
  "forecast": [
    {
      "date": "2023-05-14",
      "week_ahead": 1,
      "sales": 840592462.6
    }
  ]
}
```

## Output Workbook

The generated Excel workbook contains:

- `Dashboard` - high-level project and model summary
- `Forecasts` - final 8-week forecast for every state
- `Model Metrics` - MAE, RMSE, and MAPE for each model and state
- `Cleaned Weekly Data` - cleaned historical weekly dataset
- `Model Summary` - number of states won by each selected model

## Results

The pipeline successfully generated 8-week forecasts for all 43 states.

Average selected-model validation MAPE:

```text
2.44%
```

This metric is calculated using a time-series validation split on the last 8 historical weeks.

## Notes

The code is designed to use full production libraries when installed:

- `statsmodels` for SARIMA
- `prophet` for Prophet
- `xgboost` for XGBoost
- `tensorflow.keras` for LSTM

The model wrappers also include fallback implementations so the project can still run in constrained environments where heavier packages are unavailable. This keeps the full pipeline executable while preserving the required architecture.

## Recruiter Summary

This project demonstrates:

- End-to-end time-series forecasting
- Real-world data cleaning
- Feature engineering for forecasting
- Multiple model comparison
- Automated model selection
- Forecast reporting in Excel
- REST API deployment pattern
- Clean, modular Python project structure
