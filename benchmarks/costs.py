"""Cost per advice, local and with a cloud service, also with 100× more traffic.

python -m benchmarks.costs

Lesson 06 p. 15: cost is the cost per inference. Locally there is no invoice, so the cost comes from
measured use and labelled assumptions:

- measured: CPU seconds per advice and the peak memory from the cgroup of the container
  (results/serving/container.csv, 1 vCPU, 1 GiB), the latency, and the use of a container that does
  nothing (idle)
- assumed: the power of a busy CPU core and the price of electricity
- price list: Google Cloud Run, request-based billing, tier 1 (cloud.google.com/run/pricing, read
  on 19 November 2026, in dollars). Only as a comparison: nothing was deployed there

Scenarios: today one request per day (both hotels in one batch), 100× more traffic (100 requests per
day), and the level at which one container goes over the limit (results/serving/load.csv).
Writes results/serving/costs.csv and costs.json (used by src/research/business.py, for the ROI).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "results" / "serving"

# Assumed [my own addition, not a measurement]
WATT_PER_CORE = 15.0  # extra power of one fully busy core of a desktop processor
EURO_PER_KWH = 0.30  # electricity price for a household in Belgium, order of magnitude
DOLLAR_IN_EURO = 0.92  # conversion, assumed
# Price list of Cloud Run (request-based, tier 1), read on 19 November 2026
CLOUD = {
    "vcpu_s": 0.000024,
    "gib_s": 0.0000025,
    "per_request": 0.40 / 1_000_000,
    "vcpu": 1,
    "gib": 1,
}
CLOUD_FREE = {"vcpu_s": 180_000, "gib_s": 360_000, "requests": 2_000_000}  # per month
DAYS = 30


def idle_cpu_s_per_hour(image: str = "overbooking:local", seconds: int = 60) -> float:
    """How much CPU a running API container uses without requests."""
    name = "overbooking-idle"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "--cpus=1", "--memory=1g", image],
                   capture_output=True, check=True)  # fmt: skip
    time.sleep(15)  # do not count the startup

    def usage() -> float:
        """The CPU time the container has used so far, in seconds."""
        stat = subprocess.run(["docker", "exec", name, "cat", "/sys/fs/cgroup/cpu.stat"],
                              capture_output=True, text=True, check=True).stdout  # fmt: skip
        return (
            next(int(r.split()[1]) for r in stat.splitlines() if r.startswith("usage_usec")) / 1e6
        )

    before = usage()
    time.sleep(seconds)
    after = usage()
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    return (after - before) / seconds * 3600


def breaking_point_per_day() -> float | None:
    """Requests per day that one container handles within the p95 and error limits (load.csv)."""
    load = OUT / "load.csv"
    if not load.exists():
        return None
    b = pd.read_csv(load)
    b1 = b[(b["variant"] == "B api x1") & b["p95_ok"] & b["error_ok"]]
    return float(b1["throughput_rps"].max()) * 86_400 if len(b1) else None


def cost_row(name: str, per_day: float, latency_s: float, local: tuple, cloud_per_advice) -> dict:
    """The cost of one scenario: local (power, with idle) and Cloud Run (with and without free
    tier).
    """
    local_per_advice, local_idle_month = local
    per_month = per_day * DAYS
    vcpu_s = per_month * latency_s * CLOUD["vcpu"]
    gib_s = per_month * latency_s * CLOUD["gib"]
    paid = (
        max(vcpu_s - CLOUD_FREE["vcpu_s"], 0) * CLOUD["vcpu_s"]
        + max(gib_s - CLOUD_FREE["gib_s"], 0) * CLOUD["gib_s"]
        + max(per_month - CLOUD_FREE["requests"], 0) * CLOUD["per_request"]
    ) * DOLLAR_IN_EURO
    return {
        "scenario": name,
        "requests_per_day": per_day,
        "local_eur_per_1000": 1000 * local_per_advice,
        "local_eur_per_month": per_month * local_per_advice + local_idle_month,
        "cloud_eur_per_1000_without_free": 1000 * cloud_per_advice,
        "cloud_eur_per_month_without_free": per_month * cloud_per_advice,
        "cloud_eur_per_month_with_free": paid,
    }


def cost_table(cpu_s: float, latency_s: float, idle_hour: float) -> pd.DataFrame:
    """Cost per scenario from the measured CPU, latency and idle CPU of the container."""
    local_per_advice = cpu_s * WATT_PER_CORE / 3600 / 1000 * EURO_PER_KWH
    local_idle_month = idle_hour * 24 * DAYS * WATT_PER_CORE / 3600 / 1000 * EURO_PER_KWH
    cloud_per_advice_usd = (
        latency_s * (CLOUD["vcpu"] * CLOUD["vcpu_s"] + CLOUD["gib"] * CLOUD["gib_s"])
        + CLOUD["per_request"]
    )
    cloud_per_advice = cloud_per_advice_usd * DOLLAR_IN_EURO
    scenarios = {"vandaag (1 verzoek per dag)": 1, "100x meer verkeer": 100}
    breaking_point = breaking_point_per_day()
    if breaking_point:
        scenarios["breekpunt van één container"] = breaking_point
    local = (local_per_advice, local_idle_month)
    return pd.DataFrame(
        [cost_row(n, d, latency_s, local, cloud_per_advice) for n, d in scenarios.items()]
    )


def main() -> dict:
    """python -m benchmarks.costs: cost per advice and per month, locally and in the cloud."""
    container = pd.read_csv(OUT / "container.csv")
    slim = container[container["image"] == "overbooking:local"].iloc[0]
    cpu_s = float(slim["cpu_s_per_advice"])
    latency_s = float(slim["p50_ms"]) / 1000
    idle_hour = idle_cpu_s_per_hour()
    table = cost_table(cpu_s, latency_s, idle_hour)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "costs.csv", index=False, float_format="%.6f")
    summary = {
        "measured": {
            "cpu_s_per_advice": cpu_s,
            "latency_p50_s": latency_s,
            "idle_cpu_s_per_hour": idle_hour,
            "peak_mb": float(slim["peak_mb"]),
        },
        "assumed": {
            "watt_per_core": WATT_PER_CORE,
            "euro_per_kwh": EURO_PER_KWH,
            "dollar_in_euro": DOLLAR_IN_EURO,
        },
        "price_list": {"source": "cloud.google.com/run/pricing, 19-11-2026", **CLOUD},
        "local_eur_per_month": float(table.iloc[0]["local_eur_per_month"]),
        "render_free_eur_per_month": 0.0,
    }
    (OUT / "costs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(table.to_string(index=False) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
