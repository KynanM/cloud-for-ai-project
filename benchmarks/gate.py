"""De performancepoort in CI (taak 5.8): breekt een commit de softwaremetriek?

python -m benchmarks.gate              # 30 runs van de kern op de normale workload
python -m benchmarks.gate --runs 10

Twee grenzen, uit configs/benchmark.yaml:
- absoluut: p95 ≤ de SLO (1 000 ms)
- relatief: p95 ≤ referentie × `ci.relative_margin` (1,5). De referentie staat in
  results/software/gate_reference.json, per platform: een gedeelde CI-runner is trager en
  rumoeriger dan de desktop, dus elke machine vergelijkt met zichzelf.

Exitcode 1 als een van beide faalt. Schrijft results/software/gate.json.
"""

import os
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent.parent
BENCH = yaml.safe_load((PROJECT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
for _key, _value in BENCH["infrastructure"]["threads"].items():
    os.environ.setdefault(_key, str(_value))

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.predict import load_advice, load_model, run_job  # noqa: E402

REFERENCE = PROJECT / "results" / "software" / "gate_reference.json"
OUT = PROJECT / "results" / "software" / "gate.json"


def measure(runs: int) -> np.ndarray:
    """Meet de kern op de normale workload, `runs` keer."""
    cfg = load_config()
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    workload_file = json.loads(
        (PROJECT / "results" / "software" / "workloads.json").read_text(encoding="utf-8")
    )
    normal = workload_file["workloads"]["normal"]
    df = pd.read_csv(PROJECT / normal["file"])
    night = pd.Timestamp(normal["night"])
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    for _ in range(5):
        run_job(df.copy(), model, settings, cfg, night, as_of=as_of)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        run_job(df.copy(), model, settings, cfg, night, as_of=as_of)
        times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def key() -> str:
    """Het platform, want de referentietijden verschillen per besturingssysteem."""
    return f"{platform.system()}-{platform.machine()}"


def main(argv: list[str]) -> None:
    """python -m benchmarks.gate: faal als de kern merkbaar trager is dan de referentie."""
    parser = argparse.ArgumentParser(description="Performancepoort voor CI.")
    parser.add_argument("--runs", type=int, default=BENCH["ci"]["runs"])
    parser.add_argument(
        "--zet-reference", action="store_true", help="sla deze meting op als referentie"
    )
    args = parser.parse_args(argv)
    times = measure(args.runs)
    p95 = float(np.percentile(times, 95))
    slo = BENCH["slo"]["normal"]["p95_latency_ms"]
    references = json.loads(REFERENCE.read_text(encoding="utf-8")) if REFERENCE.exists() else {}
    if args.zet_reference:
        references[key()] = p95
        REFERENCE.write_text(json.dumps(references, indent=2), encoding="utf-8")
    ref = references.get(key())
    margin = BENCH["ci"]["relative_margin"]
    result = {
        "platform": key(),
        "runs": args.runs,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": p95,
        "slo_ms": slo,
        "reference_p95_ms": ref,
        "relative_limit_ms": None if ref is None else ref * margin,
        "absolute_ok": p95 <= slo,
        "relative_ok": True if ref is None else p95 <= ref * margin,
    }
    result["passed"] = result["absolute_ok"] and result["relative_ok"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit("Performancepoort gefaald: de softwaremetriek is verslechterd.")


if __name__ == "__main__":
    main(sys.argv[1:])
