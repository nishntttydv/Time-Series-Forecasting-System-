# End-to-End State Sales Forecasting

This project completes the case study in `Case - Study - Forecasting.pdf`.

It forecasts the next 8 weekly sales periods for every state in `Forecasting Case- Study.xlsx`, compares multiple model families, selects the best validation performer per state, and exposes forecasts through a REST API.

## Project Structure

- `src/data.py` - loads and cleans the Excel data, including mixed date parsing.
- `src/features.py` - builds lag, rolling, calendar, and holiday features.
- `src/models.py` - model wrappers for SARIMA, Prophet, XGBoost, and LSTM, with deterministic fallback implementations for constrained local environments.
- `src/pipeline.py` - trains all models, evaluates validation error, selects winners, and creates 8-week forecasts.
- `src/api.py` - FastAPI service for predictions and model metadata.
- `run_forecast.py` - one-command training and report generation.
- `outputs/forecast_results.xlsx` - generated forecast workbook.
- `model_artifacts/forecast_service.pkl` - serialized forecast payload used by the API.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train Models and Generate Forecasts

```bash
python run_forecast.py
```

This writes:

- `outputs/forecast_results.xlsx`
- `outputs/forecasts.csv`
- `outputs/model_metrics.csv`
- `model_artifacts/forecast_service.pkl`

## Run API

Production FastAPI service:

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Dependency-free local demo service:

```bash
python serve_api.py
```

Example endpoints:

- `GET /health`
- `GET /states`
- `GET /forecast/California`
- `GET /forecast/California?weeks=4`
- `POST /forecast` with body `{"state": "California", "weeks": 8}`
- `GET /metrics`

## Modeling Notes

The production path uses the required model families when their dependencies are installed:

- SARIMA via `statsmodels`
- Prophet via `prophet`
- XGBoost via `xgboost`
- LSTM via `tensorflow.keras`

The current workspace does not have those heavy packages installed, so the wrappers include transparent fallback estimators to keep the pipeline executable and auditable. In a full environment, installing `requirements.txt` enables the required libraries automatically.

Validation uses a time-series split: the last 8 historical weeks are held out for evaluation and are never used to train the model being scored. The selected model per state is the one with the lowest validation MAPE, with MAE and RMSE also reported.
