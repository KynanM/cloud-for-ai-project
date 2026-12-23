"""Where does the time go on the live service, and what happens when it gets busy?

python -m benchmarks.live_load https://<service>.onrender.com

Sends the same night (the median size of the test period) with one caller, and then with
2, 4 and 8 callers at once. Each caller waits for its answer before it sends the next request.
The first block splits the waiting time: the phases inside the API, and the rest (network, reading
the JSON, writing the log). The table goes to `results/serving/live_load.csv`.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_data, prepare
from src.serving.monitoring import portfolios
from src.train import limits

from .replay import request_before

CALLERS = [1, 2, 4, 8]


def call(client: httpx.Client, body: dict) -> dict:
    """One request: the status, the time the caller waits, and the time the API reports."""
    start = time.perf_counter()
    try:
        response = client.post("/advice", json=body)
    except httpx.TimeoutException:
        return {"status": 0, "caller_ms": (time.perf_counter() - start) * 1000}
    row = {"status": response.status_code, "caller_ms": (time.perf_counter() - start) * 1000}
    if response.status_code == 200:
        answer = response.json()
        row |= {"api_ms": answer["latency_ms"], **answer["phases_ms"]}
    return row


def main(argv: list[str]) -> None:
    """python -m benchmarks.live_load <url>: phases for one caller, then 2, 4 and 8 at once."""
    parser = argparse.ArgumentParser(description="Phases and load on the live API.")
    parser.add_argument("url", help="address of the service, without a path")
    parser.add_argument("--n", type=int, default=16, help="requests per number of callers")
    args = parser.parse_args(argv)

    cfg = load_config()
    df = prepare(load_data(cfg["data"]["path"]), cfg)
    g = limits(cfg)
    nights = list(portfolios(df, g["test_start"], g["test_end"]))
    night, part = sorted(nights, key=lambda x: len(x[1]))[len(nights) // 2]
    body = request_before(part, night, cfg)

    rows = []
    with httpx.Client(base_url=args.url, timeout=60) as client:
        client.get("/health").raise_for_status()
        call(client, body)  # the first request is slower and does not count
        health = []
        for _ in range(10):
            start = time.perf_counter()
            client.get("/health")
            health.append((time.perf_counter() - start) * 1000)
        for callers in CALLERS:
            start = time.perf_counter()
            with ThreadPoolExecutor(callers) as pool:
                part_rows = list(pool.map(lambda _: call(client, body), range(args.n)))
            seconds = time.perf_counter() - start
            rows += [{"callers": callers, "seconds": seconds, **r} for r in part_rows]

    table = pd.DataFrame(rows)
    out = cfg["results"] / "serving" / "live_load.csv"
    table.to_csv(out, index=False, float_format="%.2f")
    phases = table[table["callers"] == 1].drop(columns=["callers", "seconds", "status"])
    sys.stdout.write(f"{len(part)} bookings; /health median {np.median(health):.0f} ms\n")
    sys.stdout.write(f"median per phase, one caller, in ms:\n{phases.median().round(1)}\n")
    for callers, t in table.groupby("callers"):
        good = t[t["status"] == 200]
        sys.stdout.write(
            f"{callers} callers: {len(good)}/{len(t)} answered,"
            f" {len(good) / t['seconds'].iloc[0]:.2f} per second,"
            f" caller median {good['caller_ms'].median():.0f} ms,"
            f" p95 {good['caller_ms'].quantile(0.95):.0f} ms,"
            f" API p95 {good['api_ms'].quantile(0.95):.0f} ms\n"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
