"""Historische replay (taak 4.3): elke nacht van de testperiode, zoals de API ze had gekregen.

python -m benchmarks.replay

Voor elke nacht van april tot augustus 2017: de portefeuille van die nacht (alle actieve boekingen
die er verblijven, zonder label), het beslismoment 30 dagen ervoor (contract A), en een echt
`POST /advice` via FastAPI's TestClient. Naast het advies k komt het echte aantal annulaties van
die nacht, zoals een hotel het later zou kennen. Zo draait de hele keten: verzoek, scope, advies,
latency, en daarna de monitoring (`python -m src.serving.monitoring labels`).

De test kiest hier niets: het is een demonstratie van de keten en het bewijs voor de monitoring.
Schrijft results/business/replay.csv.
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
    """Het API-verzoek voor één nacht: de boekingen die er verblijven, as_of volgens contract A."""
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    return {
        "night": f"{night:%Y-%m-%d}",
        "as_of": f"{as_of:%Y-%m-%d}",
        "bookings": json.loads(part[list(schema.INPUT_DATA.columns)].to_json(orient="records")),
    }


def replay_rows(response, part: pd.DataFrame, night, latency: float, cfg: dict) -> list[dict]:
    """Per hotel: het advies van de API naast het echte aantal annulaties van die nacht."""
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
    """python -m benchmarks.replay: elke testnacht als API-verzoek, naast de echte uitkomst."""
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
        f" te veel {(ok['actual'] < ok['k']).mean():.1%}\n"
    )
    return table


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
