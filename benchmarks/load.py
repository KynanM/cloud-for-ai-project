"""Loadtest van de API (taak 5.5): wat gebeurt er als het druk wordt, en wat breekt eerst?

python -m benchmarks.load --url http://127.0.0.1:8000 --variant "B api x1"

Een eigen open-model-generator met asyncio en httpx [eigen aanvulling: zelfde idee als k6
`ramping-arrival-rate`, zonder extra programma]: verzoeken vertrekken op een vast ritme, ook als de
vorige nog niet terug zijn. Zo groeit de wachtrij als de service het niet bijhoudt, en zie je de
latency oplopen. Per trap (verzoeken per seconde): p50, p95, foutrate, gehaalde throughput.
Dezelfde drempels als k6: p95 < 1 000 ms en foutrate < 1 %.

Schrijft results/serving/load.csv (aangevuld per variant).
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
    """Het verzoek van de normale workload, als bytes."""
    from benchmarks.bench import request, workloads

    workload_file = workloads()["normal"]
    df = pd.read_csv(PROJECT / workload_file["file"])
    return json.dumps(request(df, workload_file)).encode()


async def step(url: str, content: bytes, rps: float, duration_s: float, timeout: float) -> dict:
    """Stuur `rps` verzoeken per seconde gedurende `duration_s`, en geef tijden en statussen."""
    import httpx

    results: list[tuple[float, int]] = []

    async def one(client):
        """Eén verzoek: latency en status naar de resultaten (status 0 bij een HTTP-fout)."""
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
    """python -m benchmarks.load: een loadtest in trappen tegen POST /advice."""
    parser = argparse.ArgumentParser(description="Loadtest van POST /advice.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--steps", default="1,2,5,10,20,40")
    parser.add_argument("--duration", type=float, default=20.0, help="seconden per trap")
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
        if row["error_rate"] > 0.5:  # verder opdrijven heeft geen zin meer
            break
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        table = pd.concat([pd.read_csv(OUT), table], ignore_index=True)
    table.to_csv(OUT, index=False, float_format="%.3f")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
