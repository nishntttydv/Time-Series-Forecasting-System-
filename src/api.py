from __future__ import annotations

import pickle
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ARTIFACT_PATH = Path("model_artifacts/forecast_service.pkl")


class ForecastRequest(BaseModel):
    state: str
    weeks: int = Field(default=8, ge=1, le=8)


app = FastAPI(title="State Sales Forecast API", version="1.0.0")


def _load_payload():
    if not ARTIFACT_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Run python run_forecast.py first.")
    with ARTIFACT_PATH.open("rb") as f:
        return pickle.load(f)


@app.get("/health")
def health():
    return {"status": "ok", "artifact_exists": ARTIFACT_PATH.exists()}


@app.get("/states")
def states():
    payload = _load_payload()
    return {"states": sorted(payload["forecasts"]["state"].unique().tolist())}


@app.get("/forecast/{state}")
def forecast_state(state: str, weeks: int = 8):
    payload = _load_payload()
    forecasts = payload["forecasts"]
    match = forecasts[forecasts["state"].str.lower() == state.lower()].head(weeks)
    if match.empty:
        raise HTTPException(status_code=404, detail=f"No forecast found for state '{state}'")
    return {
        "state": match["state"].iloc[0],
        "selected_model": match["selected_model"].iloc[0],
        "backend": match["backend"].iloc[0],
        "validation_mape": float(match["validation_mape"].iloc[0]),
        "forecast": [
            {
                "date": row.forecast_date.strftime("%Y-%m-%d"),
                "week_ahead": int(row.week_ahead),
                "sales": round(float(row.forecast_sales), 2),
            }
            for row in match.itertuples(index=False)
        ],
    }


@app.post("/forecast")
def forecast_post(request: ForecastRequest):
    return forecast_state(request.state, request.weeks)


@app.get("/metrics")
def metrics():
    payload = _load_payload()
    best = payload["metrics"].sort_values(["state", "mape"]).groupby("state").head(1)
    return {
        "best_models": [
            {
                "state": row.state,
                "model": row.model,
                "backend": row.backend,
                "mape": round(float(row.mape), 4),
                "mae": round(float(row.mae), 2),
                "rmse": round(float(row.rmse), 2),
            }
            for row in best.itertuples(index=False)
        ]
    }
