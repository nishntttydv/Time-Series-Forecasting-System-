from __future__ import annotations

import json
import pickle
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


ARTIFACT_PATH = Path("model_artifacts/forecast_service.pkl")


def _json_safe(value):
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    try:
        import numpy as np

        if isinstance(value, (np.integer, np.floating)):
            return value.item()
    except Exception:
        pass
    return value


def _load_payload():
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Run python run_forecast.py first.")
    with ARTIFACT_PATH.open("rb") as f:
        return pickle.load(f)


class ForecastHandler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, default=_json_safe).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/health":
                self._send(200, {"status": "ok", "artifact_exists": ARTIFACT_PATH.exists()})
                return

            payload = _load_payload()
            if parsed.path == "/states":
                states = sorted(payload["forecasts"]["state"].unique().tolist())
                self._send(200, {"states": states})
                return

            if parsed.path.startswith("/forecast/"):
                state = unquote(parsed.path.removeprefix("/forecast/"))
                weeks = int(parse_qs(parsed.query).get("weeks", ["8"])[0])
                forecasts = payload["forecasts"]
                match = forecasts[forecasts["state"].str.lower() == state.lower()].head(max(1, min(8, weeks)))
                if match.empty:
                    self._send(404, {"detail": f"No forecast found for state '{state}'"})
                    return
                response = {
                    "state": match["state"].iloc[0],
                    "selected_model": match["selected_model"].iloc[0],
                    "backend": match["backend"].iloc[0],
                    "validation_mape": round(float(match["validation_mape"].iloc[0]), 4),
                    "forecast": [
                        {
                            "date": row.forecast_date.strftime("%Y-%m-%d"),
                            "week_ahead": int(row.week_ahead),
                            "sales": round(float(row.forecast_sales), 2),
                        }
                        for row in match.itertuples(index=False)
                    ],
                }
                self._send(200, response)
                return

            if parsed.path == "/metrics":
                best = payload["metrics"].sort_values(["state", "mape"]).groupby("state").head(1)
                self._send(
                    200,
                    {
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
                    },
                )
                return

            self._send(404, {"detail": "Not found"})
        except Exception as exc:
            self._send(500, {"detail": str(exc)})


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), ForecastHandler)
    print("Serving forecasts at http://127.0.0.1:8000")
    print("Try http://127.0.0.1:8000/forecast/California")
    server.serve_forever()


if __name__ == "__main__":
    main()
