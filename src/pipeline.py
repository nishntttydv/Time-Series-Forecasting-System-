from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_sales_data, summarize_dataset
from .models import model_suite


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = actual.astype(float)
    predicted = predicted.astype(float)
    err = actual - predicted
    denom = np.where(actual == 0, np.nan, actual)
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.nanmean(np.abs(err / denom)) * 100),
    }


def run_pipeline(input_path: str | Path, horizon: int = 8, validation_weeks: int = 8) -> dict[str, pd.DataFrame]:
    data = load_sales_data(input_path)
    info = summarize_dataset(data)
    all_metrics = []
    all_forecasts = []

    for state, group in data.groupby("State", sort=True):
        group = group.sort_values("Date").reset_index(drop=True)
        train = group.iloc[:-validation_weeks].copy()
        valid = group.iloc[-validation_weeks:].copy()
        best = None
        fitted_candidates = []

        for model in model_suite():
            fitted = model.fit(train)
            valid_pred = fitted.predict(train, validation_weeks)
            scores = _metrics(valid["Total"].to_numpy(dtype=float), valid_pred)
            row = {
                "state": state,
                "model": fitted.name,
                "backend": fitted.backend,
                "validation_start": valid["Date"].min(),
                "validation_end": valid["Date"].max(),
                **scores,
            }
            all_metrics.append(row)
            fitted_candidates.append((fitted, row))
            if best is None or row["mape"] < best[1]["mape"]:
                best = (fitted, row)

        assert best is not None
        best_model = best[0].fit(group)
        future_values = best_model.predict(group, horizon)
        future_dates = pd.date_range(group["Date"].max() + pd.Timedelta(days=7), periods=horizon, freq="W-SUN")
        for step, (date, yhat) in enumerate(zip(future_dates, future_values), start=1):
            all_forecasts.append(
                {
                    "state": state,
                    "forecast_date": date,
                    "week_ahead": step,
                    "forecast_sales": float(yhat),
                    "selected_model": best_model.name,
                    "backend": best_model.backend,
                    "validation_mape": best[1]["mape"],
                }
            )

    metrics = pd.DataFrame(all_metrics).sort_values(["state", "mape"]).reset_index(drop=True)
    forecasts = pd.DataFrame(all_forecasts).sort_values(["state", "forecast_date"]).reset_index(drop=True)
    summary = (
        metrics.loc[metrics.groupby("state")["mape"].idxmin()]
        .groupby("model", as_index=False)
        .agg(states_selected=("state", "count"), avg_mape=("mape", "mean"), avg_mae=("mae", "mean"))
        .sort_values(["states_selected", "avg_mape"], ascending=[False, True])
    )
    dataset_summary = pd.DataFrame(
        [
            {
                "rows": info.rows,
                "states": info.states,
                "start_date": info.start_date,
                "end_date": info.end_date,
                "frequency": info.frequency,
                "forecast_horizon_weeks": horizon,
                "validation_weeks": validation_weeks,
            }
        ]
    )
    return {
        "clean_data": data,
        "metrics": metrics,
        "forecasts": forecasts,
        "model_summary": summary,
        "dataset_summary": dataset_summary,
    }


def save_service_payload(results: dict[str, pd.DataFrame], path: str | Path) -> None:
    payload = {
        "forecasts": results["forecasts"],
        "metrics": results["metrics"],
        "model_summary": results["model_summary"],
        "dataset_summary": results["dataset_summary"],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f)
