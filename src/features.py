from __future__ import annotations

import numpy as np
import pandas as pd


US_HOLIDAY_MONTH_DAYS = {
    (1, 1),
    (7, 4),
    (11, 11),
    (12, 25),
}


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["State", "Date"]).copy()
    out["weekofyear"] = out["Date"].dt.isocalendar().week.astype(int)
    out["day_of_week"] = out["Date"].dt.dayofweek
    out["month"] = out["Date"].dt.month
    out["year"] = out["Date"].dt.year
    out["time_idx"] = out.groupby("State").cumcount()
    out["holiday_flag"] = out["Date"].map(lambda d: int((d.month, d.day) in US_HOLIDAY_MONTH_DAYS))
    return out


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    grouped = out.groupby("State")["Total"]
    for lag in (1, 7, 30):
        out[f"lag_{lag}"] = grouped.shift(lag)
    out["rolling_mean_4"] = grouped.shift(1).rolling(4, min_periods=1).mean().reset_index(level=0, drop=True)
    out["rolling_std_4"] = grouped.shift(1).rolling(4, min_periods=2).std().reset_index(level=0, drop=True)
    out["rolling_mean_8"] = grouped.shift(1).rolling(8, min_periods=1).mean().reset_index(level=0, drop=True)
    out["rolling_std_8"] = grouped.shift(1).rolling(8, min_periods=2).std().reset_index(level=0, drop=True)
    return out.replace([np.inf, -np.inf], np.nan)


def supervised_feature_columns() -> list[str]:
    return [
        "time_idx",
        "weekofyear",
        "day_of_week",
        "month",
        "year",
        "holiday_flag",
        "lag_1",
        "lag_7",
        "lag_30",
        "rolling_mean_4",
        "rolling_std_4",
        "rolling_mean_8",
        "rolling_std_8",
    ]
