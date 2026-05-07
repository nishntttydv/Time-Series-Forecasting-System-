from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.pipeline import run_pipeline, save_service_payload


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "Forecasting Case- Study.xlsx"
OUTPUT_DIR = ROOT / "outputs"
ARTIFACT_DIR = ROOT / "model_artifacts"


def _format_workbook(path: Path) -> None:
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E79")
    sub_fill = PatternFill("solid", fgColor="D9EAF7")
    white = "FFFFFF"

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = Font(color=white, bold=True)
            cell.alignment = Alignment(horizontal="center")
        for col in range(1, ws.max_column + 1):
            letter = get_column_letter(col)
            max_len = max(len(str(ws.cell(row=row, column=col).value or "")) for row in range(1, min(ws.max_row, 80) + 1))
            ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 28)

    dashboard = wb["Dashboard"]
    dashboard.freeze_panes = None
    dashboard["A1"] = "State Sales Forecasting - Executive Summary"
    dashboard["A1"].font = Font(size=16, bold=True, color="1F4E79")
    dashboard.merge_cells("A1:H1")
    for row in dashboard.iter_rows(min_row=3, max_row=8, min_col=1, max_col=2):
        for cell in row:
            cell.fill = sub_fill

    model_rows = dashboard.max_row
    if model_rows >= 12:
        chart = BarChart()
        chart.title = "States Selected by Model"
        chart.y_axis.title = "States"
        chart.x_axis.title = "Model"
        data = Reference(dashboard, min_col=2, min_row=11, max_row=14)
        cats = Reference(dashboard, min_col=1, min_row=12, max_row=14)
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        chart.height = 7
        chart.width = 13
        dashboard.add_chart(chart, "D10")

    if "Forecasts" in wb.sheetnames:
        ws = wb["Forecasts"]
        line = LineChart()
        line.title = "First State 8-Week Forecast"
        line.y_axis.title = "Sales"
        line.x_axis.title = "Forecast Date"
        data = Reference(ws, min_col=4, min_row=1, max_row=9)
        cats = Reference(ws, min_col=2, min_row=2, max_row=9)
        line.add_data(data, titles_from_data=True)
        line.set_categories(cats)
        line.height = 7
        line.width = 15
        dashboard.add_chart(line, "D26")

    wb.save(path)


def write_report(results: dict[str, pd.DataFrame], path: Path) -> None:
    ds = results["dataset_summary"].copy()
    model_summary = results["model_summary"].copy()
    metrics = results["metrics"].copy()
    forecasts = results["forecasts"].copy()
    clean = results["clean_data"].copy()

    best = metrics.sort_values(["state", "mape"]).groupby("state").head(1)
    dashboard_rows = [
        ["Metric", "Value"],
        ["Rows after cleaning", int(ds.loc[0, "rows"])],
        ["States", int(ds.loc[0, "states"])],
        ["History start", ds.loc[0, "start_date"].strftime("%Y-%m-%d")],
        ["History end", ds.loc[0, "end_date"].strftime("%Y-%m-%d")],
        ["Frequency", ds.loc[0, "frequency"]],
        ["Forecast horizon", f"{int(ds.loc[0, 'forecast_horizon_weeks'])} weeks"],
        ["Average selected-model MAPE", best["mape"].mean()],
        [],
        ["Model", "States Selected", "Average MAPE", "Average MAE"],
    ]
    for row in model_summary.itertuples(index=False):
        dashboard_rows.append([row.model, int(row.states_selected), float(row.avg_mape), float(row.avg_mae)])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(dashboard_rows).to_excel(writer, sheet_name="Dashboard", index=False, header=False)
        forecasts.to_excel(writer, sheet_name="Forecasts", index=False)
        metrics.to_excel(writer, sheet_name="Model Metrics", index=False)
        clean.to_excel(writer, sheet_name="Cleaned Weekly Data", index=False)
        model_summary.to_excel(writer, sheet_name="Model Summary", index=False)
    _format_workbook(path)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    results = run_pipeline(INPUT, horizon=8, validation_weeks=8)

    results["forecasts"].to_csv(OUTPUT_DIR / "forecasts.csv", index=False)
    results["metrics"].to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    write_report(results, OUTPUT_DIR / "forecast_results.xlsx")
    save_service_payload(results, ARTIFACT_DIR / "forecast_service.pkl")

    best = results["metrics"].sort_values(["state", "mape"]).groupby("state").head(1)
    print(f"Completed forecasts for {results['forecasts']['state'].nunique()} states.")
    print(f"Average selected-model MAPE: {best['mape'].mean():.2f}%")
    print(f"Workbook: {OUTPUT_DIR / 'forecast_results.xlsx'}")
    print(f"API artifact: {ARTIFACT_DIR / 'forecast_service.pkl'}")


if __name__ == "__main__":
    main()
