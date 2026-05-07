from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DatasetInfo:
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    states: int
    rows: int
    frequency: str


def _parse_case_date(value: object) -> pd.Timestamp:
    """Normalize mixed Excel dates and day-first text dates.

    The source workbook stores dates in two ways. Text dates use day-first
    format. Ambiguous dates were converted by Excel into month-first datetime
    objects, so 2019-01-12 actually represents 01-12-2019.
    """

    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
        return pd.Timestamp(year=stamp.year, month=stamp.day, day=stamp.month)
    return pd.to_datetime(value, dayfirst=True, errors="raise")


def load_sales_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    required = {"State", "Date", "Total", "Category"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    cleaned = df.copy()
    cleaned["Date"] = cleaned["Date"].map(_parse_case_date)
    cleaned["Total"] = pd.to_numeric(cleaned["Total"], errors="coerce")
    cleaned["Category"] = cleaned["Category"].fillna("Unknown")

    cleaned = cleaned.dropna(subset=["State", "Date", "Total"])
    cleaned = cleaned.groupby(["State", "Date"], as_index=False).agg(
        Total=("Total", "sum"),
        Category=("Category", "first"),
    )
    cleaned = cleaned.sort_values(["State", "Date"]).reset_index(drop=True)
    return complete_weekly_panel(cleaned)


def complete_weekly_panel(df: pd.DataFrame) -> pd.DataFrame:
    states = sorted(df["State"].unique())
    dates = pd.date_range(df["Date"].min(), df["Date"].max(), freq="W-SUN")
    grid = pd.MultiIndex.from_product([states, dates], names=["State", "Date"]).to_frame(index=False)
    merged = grid.merge(df, on=["State", "Date"], how="left")

    merged["Category"] = merged.groupby("State")["Category"].ffill().bfill()
    merged["Total"] = merged.groupby("State")["Total"].transform(lambda s: s.interpolate().ffill().bfill())
    return merged.sort_values(["State", "Date"]).reset_index(drop=True)


def summarize_dataset(df: pd.DataFrame) -> DatasetInfo:
    return DatasetInfo(
        start_date=df["Date"].min(),
        end_date=df["Date"].max(),
        states=df["State"].nunique(),
        rows=len(df),
        frequency="W-SUN",
    )
