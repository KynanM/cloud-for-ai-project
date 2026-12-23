"""Historical replay: every night of the test period, as the API would have received it.

python -m benchmarks.replay

For every night from April to August 2017: the portfolio of that night (all active bookings that
stay there, without a label), the decision date 30 days before (contract A), and a real `POST
/advice` through FastAPI's TestClient. Next to the advice k comes the real number of cancellations
of that night, as a hotel would know it later. This runs the whole chain: request, scope, advice,
latency, and then the monitoring (`python -m src.serving.monitoring labels`).

The test chooses nothing here: it is a demonstration of the chain and the evidence for the
monitoring. Writes results/business/replay.csv.
"""

import json
import sys
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src import schema
from src.config import PROJECT, load_config
from src.data import arrival_date, load_data, prepare, stop_on_error
from src.serving.api import app
from src.train import limits

OUT = PROJECT / "results" / "business" / "replay.csv"


def request_before(part: pd.DataFrame, night: pd.Timestamp, cfg: dict) -> dict:
    """The API request for one night: the bookings that stay there, as_of following contract A."""
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    return {
        "night": f"{night:%Y-%m-%d}",
        "as_of": f"{as_of:%Y-%m-%d}",
        "bookings": json.loads(part[list(schema.INPUT_DATA.columns)].to_json(orient="records")),
    }


def replay_rows(response, part: pd.DataFrame, night, latency: float, cfg: dict) -> list[dict]:
    """Per hotel: the advice of the API next to the real number of cancellations of that night."""
    if response.status_code != 200:
        return [{"night": night, "status": response.status_code, "latency_ms": latency}]
    content = response.json()
    excluded = {u["row"] for u in content["excluded"]}
    within = part.iloc[[i for i in range(len(part)) if i not in excluded]]
    actual = within.groupby("hotel")[cfg["target"]].sum()
    return [
        {
            "night": night,
            "hotel": a["hotel"],
            "bookings": a["bookings"],
            "expected": a["expected"],
            "k": a["k"],
            "actual": int(actual.get(a["hotel"], 0)),
            "excluded": len(excluded),
            "status": 200,
            "latency_ms": latency,
            "server_ms": content["latency_ms"],
        }
        for a in content["advice"]
    ]


@stop_on_error()
def main() -> pd.DataFrame:
    """python -m benchmarks.replay: every test night as an API request, next to the real outcome."""
    cfg = load_config()
    df = prepare(load_data(cfg["data"]["path"]), cfg)
    g = limits(cfg)
    arrival = arrival_date(df)
    departure = arrival + pd.to_timedelta(
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"], unit="D"
    )
    rows = []
    with TestClient(app) as client:
        for night in pd.date_range(g["test_start"], g["test_end"], freq="D"):
            part = df[(arrival <= night) & (night < departure)]
            if part.empty:
                continue
            start = time.perf_counter()
            response = client.post("/advice", json=request_before(part, night, cfg))
            latency = (time.perf_counter() - start) * 1000
            rows += replay_rows(response, part, night, latency, cfg)
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.3f")
    ok = table[table["status"] == 200]
    sys.stdout.write(
        f"{ok['night'].nunique()} nachten, {len(table) - len(ok)} mislukt;"
        f" latency p50 {np.percentile(ok['latency_ms'], 50):.0f} ms,"
        f" p95 {np.percentile(ok['latency_ms'], 95):.0f} ms;"
        f" too many {(ok['actual'] < ok['k']).mean():.1%}\n"
    )
    return table


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
