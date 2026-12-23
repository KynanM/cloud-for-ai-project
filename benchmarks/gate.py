"""The performance gate in the CI: does a commit break the software metric?

python -m benchmarks.gate              # 30 runs of the core on the normal workload
python -m benchmarks.gate --runs 10

Two limits, from configs/benchmark.yaml:
- absolute: p95 ≤ the SLO (1,000 ms)
- relative: p95 ≤ reference × `ci.relative_margin` (1.5). The reference is in
  results/software/gate_reference.json, per platform: a shared CI runner is slower and noisier than
  the desktop, so every machine is compared with itself.

Exit code 1 if one of the two fails. Writes results/software/gate.json.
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
    """Measure the core on the normal workload, `runs` times."""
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
    """The platform, because the reference times differ per operating system."""
    return f"{platform.system()}-{platform.machine()}"


def main(argv: list[str]) -> None:
    """python -m benchmarks.gate: fail if the core is clearly slower than the reference."""
    parser = argparse.ArgumentParser(description="Performance gate for the CI.")
    parser.add_argument("--runs", type=int, default=BENCH["ci"]["runs"])
    parser.add_argument(
        "--zet-reference", action="store_true", help="save this measurement as the reference"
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
        raise SystemExit("Performance gate failed: the software metric got worse.")


if __name__ == "__main__":
    main(sys.argv[1:])
