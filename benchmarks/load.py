"""Load test of the API: what happens when it gets busy, and what breaks first?

python -m benchmarks.load --url http://127.0.0.1:8000 --variant "B api x1"

My own open-model generator with asyncio and httpx [my own addition: the same idea as k6
`ramping-arrival-rate`, without an extra program]: requests leave at a fixed rate, also if the
previous ones are not back yet. The queue then grows if the service cannot keep up, and you see the
latency rise. Per step (requests per second): p50, p95, error rate, throughput reached.
The same thresholds as k6: p95 < 1,000 ms and error rate < 1 %.

Writes results/serving/load.csv (added to per variant).
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "results" / "serving" / "load.csv"
BENCH = yaml.safe_load((PROJECT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))


def body() -> bytes:
    """The request of the normal workload, as bytes."""
    from benchmarks.bench import request, workloads

    workload_file = workloads()["normal"]
    df = pd.read_csv(PROJECT / workload_file["file"])
    return json.dumps(request(df, workload_file)).encode()


async def step(url: str, content: bytes, rps: float, duration_s: float, timeout: float) -> dict:
    """Send `rps` requests per second during `duration_s`, and return times and statuses."""
    import httpx

    results: list[tuple[float, int]] = []

    async def one(client):
        """One request: latency and status to the results (status 0 on an HTTP error)."""
        start = time.perf_counter()
        try:
            r = await client.post(
                "/advice", content=content, headers={"content-type": "application/json"}
            )
            status = r.status_code
        except httpx.HTTPError:
            status = 0
        results.append(((time.perf_counter() - start) * 1000, status))

    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=100)
    async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits) as client:
        taken = []
        begin = time.perf_counter()
        n = int(rps * duration_s)
        for i in range(n):
            wait = begin + i / rps - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
            taken.append(asyncio.create_task(one(client)))
        await asyncio.gather(*taken)
        total = time.perf_counter() - begin
    lat = np.array([r[0] for r in results if r[1] == 200])
    errors = sum(1 for r in results if r[1] != 200)
    slo = BENCH["slo"]["normal"]["p95_latency_ms"]
    p95 = float(np.percentile(lat, 95)) if len(lat) else np.nan
    return {
        "offered_rps": rps,
        "requests": len(results),
        "passed": int(len(lat)),
        "error_rate": errors / max(len(results), 1),
        "throughput_rps": len(lat) / total,
        "p50_ms": float(np.percentile(lat, 50)) if len(lat) else np.nan,
        "p95_ms": p95,
        "max_ms": float(lat.max()) if len(lat) else np.nan,
        "p95_ok": bool(p95 < slo),
        "error_ok": errors / max(len(results), 1) < 0.01,
    }


def main(argv: list[str]) -> None:
    """python -m benchmarks.load: a load test in steps on POST /advice."""
    parser = argparse.ArgumentParser(description="Load test of POST /advice.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--steps", default="1,2,5,10,20,40")
    parser.add_argument("--duration", type=float, default=20.0, help="seconds per step")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    content = body()
    rows = []
    for rps in [float(x) for x in args.steps.split(",")]:
        row = asyncio.run(step(args.url, content, rps, args.duration, args.timeout))
        row["variant"] = args.variant
        rows.append(row)
        sys.stdout.write(json.dumps(row) + "\n")
        sys.stdout.flush()
        if row["error_rate"] > 0.5:  # there is no point in going higher
            break
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        table = pd.concat([pd.read_csv(OUT), table], ignore_index=True)
    table.to_csv(OUT, index=False, float_format="%.3f")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
