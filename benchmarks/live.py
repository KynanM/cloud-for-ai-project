"""Send realistic requests to the live API, so its log holds something to measure.

python -m benchmarks.live https://<service>.onrender.com

Sends `--n` nights of the test period, spread evenly, exactly as in the replay. The last request is
shifted on purpose: its `adr` is the price per stay instead of per night, a unit error the schema
does not see. The drift check has to flag that request and no other.

There is a pause between the requests: every booking is one log line, and Render keeps at most 6,000
lines per minute. The figures for the report come from the log of the service itself:
`python -m src.serving.monitoring report --log <file>`. This script only prints what the caller
sees, network included.
"""

import argparse
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_data, prepare
from src.serving.monitoring import portfolios
from src.train import limits

from .replay import request_before


def per_stay(part: pd.DataFrame) -> pd.DataFrame:
    """The same bookings with the price per stay in `adr`."""
    nights = part["stays_in_weekend_nights"] + part["stays_in_week_nights"]
    return part.assign(adr=part["adr"] * nights)


def main(argv: list[str]) -> None:
    """python -m benchmarks.live <url>: n nights to the live API, the last one shifted."""
    parser = argparse.ArgumentParser(description="Send test nights to the live API.")
    parser.add_argument("url", help="address of the service, without a path")
    parser.add_argument("--n", type=int, default=30, help="number of normal requests")
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between requests")
    args = parser.parse_args(argv)

    cfg = load_config()
    df = prepare(load_data(cfg["data"]["path"]), cfg)
    g = limits(cfg)
    nights = list(portfolios(df, g["test_start"], g["test_end"]))
    chosen = [nights[i] for i in np.linspace(0, len(nights) - 1, args.n).astype(int)]
    night, part = chosen[len(chosen) // 2]
    chosen.append((night, per_stay(part)))

    times = []
    with httpx.Client(base_url=args.url, timeout=120) as client:
        # A free instance sleeps: wake it up first, and show how long that took
        start = time.perf_counter()
        client.get("/health").raise_for_status()
        sys.stdout.write(f"first answer from /health after {time.perf_counter() - start:.1f} s\n")
        for night, part in chosen:
            body = request_before(part, night, cfg)
            start = time.perf_counter()
            client.post("/advice", json=body).raise_for_status()
            times.append((time.perf_counter() - start) * 1000)
            time.sleep(args.pause)
    sys.stdout.write(
        f"{len(times)} requests, seen by the caller: median {np.percentile(times, 50):.0f} ms,"
        f" p95 {np.percentile(times, 95):.0f} ms\n"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
