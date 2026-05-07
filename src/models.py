from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .features import add_lag_features, supervised_feature_columns


class Forecaster(Protocol):
    name: str
    backend: str

    def fit(self, train: pd.DataFrame) -> "Forecaster":
        ...

    def predict(self, history: pd.DataFrame, periods: int) -> np.ndarray:
        ...


def _seasonal_fallback(history: pd.DataFrame, periods: int, trend_window: int = 8) -> np.ndarray:
    y = history["Total"].to_numpy(dtype=float)
    if len(y) == 0:
        return np.zeros(periods)
    last = y[-1]
    recent = y[-trend_window:] if len(y) >= trend_window else y
    prior = y[-52:-52 + periods] if len(y) >= 52 + periods else np.array([])
    trend = (recent[-1] - recent[0]) / max(len(recent) - 1, 1)
    preds = []
    for i in range(periods):
        seasonal = prior[i] if i < len(prior) else np.mean(recent)
        level = last + trend * (i + 1)
        preds.append(0.65 * seasonal + 0.35 * level)
    return np.maximum(np.array(preds), 0)


def _ridge_predict(train: pd.DataFrame, periods: int, alpha: float = 1.0) -> np.ndarray:
    work = add_lag_features(train).dropna().copy()
    features = supervised_feature_columns()
    if len(work) < 10:
        return _seasonal_fallback(train, periods)

    x = work[features].to_numpy(dtype=float)
    y = work["Total"].to_numpy(dtype=float)
    means = np.nanmean(x, axis=0)
    stds = np.nanstd(x, axis=0)
    stds[stds == 0] = 1
    xz = (np.nan_to_num(x, nan=means) - means) / stds
    design = np.c_[np.ones(len(xz)), xz]
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0
    coef = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y

    rolling = train[["State", "Date", "Total", "Category"]].copy()
    out = []
    for _ in range(periods):
        next_date = rolling["Date"].max() + pd.Timedelta(days=7)
        row = pd.DataFrame(
            {
                "State": [rolling["State"].iloc[0]],
                "Date": [next_date],
                "Total": [np.nan],
                "Category": [rolling["Category"].iloc[0]],
            }
        )
        temp = pd.concat([rolling, row], ignore_index=True)
        feature_row = add_lag_features(temp).iloc[[-1]]
        xf = feature_row[features].to_numpy(dtype=float)
        xf = (np.nan_to_num(xf, nan=means) - means) / stds
        pred = float(np.r_[1, xf[0]] @ coef)
        pred = max(pred, 0.0)
        out.append(pred)
        rolling.loc[len(rolling)] = [rolling["State"].iloc[0], next_date, pred, rolling["Category"].iloc[0]]
    return np.array(out)


@dataclass
class SarimaForecaster:
    name: str = "SARIMA"
    backend: str = "fallback_seasonal"
    fitted_model: object | None = None

    def fit(self, train: pd.DataFrame) -> "SarimaForecaster":
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            self.fitted_model = SARIMAX(
                train["Total"].astype(float),
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            self.backend = "statsmodels_sarimax"
        except Exception:
            self.fitted_model = None
            self.backend = "fallback_seasonal"
        return self

    def predict(self, history: pd.DataFrame, periods: int) -> np.ndarray:
        if self.fitted_model is not None:
            return np.maximum(np.asarray(self.fitted_model.forecast(periods), dtype=float), 0)
        return _seasonal_fallback(history, periods)


@dataclass
class ProphetForecaster:
    name: str = "Prophet"
    backend: str = "fallback_trend_seasonal"
    fitted_model: object | None = None

    def fit(self, train: pd.DataFrame) -> "ProphetForecaster":
        try:
            from prophet import Prophet

            prophet_df = train.rename(columns={"Date": "ds", "Total": "y"})[["ds", "y"]]
            model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            model.fit(prophet_df)
            self.fitted_model = model
            self.backend = "prophet"
        except Exception:
            self.fitted_model = None
            self.backend = "fallback_trend_seasonal"
        return self

    def predict(self, history: pd.DataFrame, periods: int) -> np.ndarray:
        if self.fitted_model is not None:
            future = self.fitted_model.make_future_dataframe(periods=periods, freq="W-SUN")
            forecast = self.fitted_model.predict(future).tail(periods)["yhat"].to_numpy(dtype=float)
            return np.maximum(forecast, 0)
        return _seasonal_fallback(history, periods, trend_window=12)


@dataclass
class XGBoostForecaster:
    name: str = "XGBoost"
    backend: str = "fallback_ridge_lag_model"
    fitted_model: object | None = None
    means: np.ndarray | None = None

    def fit(self, train: pd.DataFrame) -> "XGBoostForecaster":
        try:
            from xgboost import XGBRegressor

            work = add_lag_features(train).dropna().copy()
            features = supervised_feature_columns()
            model = XGBRegressor(
                n_estimators=250,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=42,
            )
            model.fit(work[features], work["Total"])
            self.fitted_model = model
            self.backend = "xgboost"
        except Exception:
            self.fitted_model = None
            self.backend = "fallback_ridge_lag_model"
        return self

    def predict(self, history: pd.DataFrame, periods: int) -> np.ndarray:
        if self.fitted_model is None:
            return _ridge_predict(history, periods, alpha=5.0)

        rolling = history[["State", "Date", "Total", "Category"]].copy()
        features = supervised_feature_columns()
        out = []
        for _ in range(periods):
            next_date = rolling["Date"].max() + pd.Timedelta(days=7)
            row = pd.DataFrame({"State": [rolling["State"].iloc[0]], "Date": [next_date], "Total": [np.nan], "Category": [rolling["Category"].iloc[0]]})
            feature_row = add_lag_features(pd.concat([rolling, row], ignore_index=True)).iloc[[-1]]
            pred = max(float(self.fitted_model.predict(feature_row[features])[0]), 0.0)
            out.append(pred)
            rolling.loc[len(rolling)] = [rolling["State"].iloc[0], next_date, pred, rolling["Category"].iloc[0]]
        return np.array(out)


@dataclass
class LstmForecaster:
    name: str = "LSTM"
    backend: str = "fallback_sequence_ridge"
    fitted_model: object | None = None
    scaler: tuple[float, float] | None = None

    def fit(self, train: pd.DataFrame) -> "LstmForecaster":
        try:
            from tensorflow.keras.layers import LSTM, Dense
            from tensorflow.keras.models import Sequential

            y = train["Total"].to_numpy(dtype=float)
            if len(y) < 40:
                raise ValueError("Not enough data for LSTM")
            mean, std = float(y.mean()), float(y.std() or 1)
            yz = (y - mean) / std
            lookback = 12
            x, target = [], []
            for i in range(lookback, len(yz)):
                x.append(yz[i - lookback:i])
                target.append(yz[i])
            x = np.array(x).reshape(-1, lookback, 1)
            target = np.array(target)
            model = Sequential([LSTM(24, input_shape=(lookback, 1)), Dense(1)])
            model.compile(optimizer="adam", loss="mse")
            model.fit(x, target, epochs=25, batch_size=16, verbose=0)
            self.fitted_model = (model, lookback)
            self.scaler = (mean, std)
            self.backend = "tensorflow_keras"
        except Exception:
            self.fitted_model = None
            self.backend = "fallback_sequence_ridge"
        return self

    def predict(self, history: pd.DataFrame, periods: int) -> np.ndarray:
        if self.fitted_model is None or self.scaler is None:
            return _ridge_predict(history, periods, alpha=20.0)

        model, lookback = self.fitted_model
        mean, std = self.scaler
        seq = ((history["Total"].to_numpy(dtype=float) - mean) / std).tolist()
        out = []
        for _ in range(periods):
            x = np.array(seq[-lookback:]).reshape(1, lookback, 1)
            pred_z = float(model.predict(x, verbose=0)[0][0])
            seq.append(pred_z)
            out.append(max(pred_z * std + mean, 0.0))
        return np.array(out)


def model_suite() -> list[Forecaster]:
    return [SarimaForecaster(), ProphetForecaster(), XGBoostForecaster(), LstmForecaster()]
