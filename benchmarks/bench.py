"""Measure the software metric: latency over the whole path, repeated. See docs/softwaremetric.md.

python -m benchmarks.bench --targets core,cli --models boosting
python -m benchmarks.bench --targets http --url http://127.0.0.1:8000 --workloads normal
python -m benchmarks.bench --summary          # only calculate summary.csv again

Targets:
  core  run_job() in this process: the path without HTTP (10 warm-up + 200 measured)
  cli   python -m src.predict as a new process: imports, load the model, read, write (30 times)
  http  POST /advice to a running API: the whole path, the primary metric (10 + 200)

Every run is a row in results/software/raw_runs.csv (added to, never overwritten);
summary.csv is calculated again from all raw rows each time.
"""

import os
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent.parent
# Windows console: tables with é, ë and → without a UnicodeEncodeError
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
BENCH = yaml.safe_load((PROJECT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
# Before numpy and scikit-learn are loaded: the thread limit of the reference infrastructure
for _key, _value in BENCH["infrastructure"]["threads"].items():
    os.environ.setdefault(_key, str(_value))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from datetime import UTC, datetime  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.predict import load_advice, load_model, run_job  # noqa: E402
from src.serving.manifest import commit  # noqa: E402
from src.serving.timing import Timing  # noqa: E402

OUT = PROJECT / "results" / "software"
RAW = OUT / "raw_runs.csv"
SUMMARY = OUT / "summary.csv"
WORKLOADS = OUT / "workloads.json"
MODEL_DIR = PROJECT / "models" / "bench"
KINDS = ["rule_of_thumb", "logreg", "boosting"]


def cpu_model() -> str:
    """The name of the processor, to store with the measurements."""
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            return out.stdout.strip() or platform.processor()
        except OSError:
            return platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def environment(target: str, infrastructure: dict | None = None) -> dict:
    """What belongs to every raw row: code, machine and limits."""
    infra = infrastructure or {"cpus": "host", "memory": "host"}
    return {
        "code_commit": commit(),
        "platform": platform.platform(),
        "cpu_model": CPU_MODEL,
        "cpus": infra["cpus"],
        "memory": infra["memory"],
        "threads": os.environ.get("OMP_NUM_THREADS", ""),
        "target": target,
    }


CPU_MODEL = cpu_model()


def workloads() -> dict:
    """The workloads from results/software/workloads.json."""
    if not WORKLOADS.exists():
        raise SystemExit("No workloads: run python -m benchmarks.workloads first")
    return json.loads(WORKLOADS.read_text(encoding="utf-8"))["workloads"]


def bench_config(kind: str) -> Path:
    """A config for `kind`, with model, advice and manifest in models/bench/<kind>/.

    The default config with only model.kind and the paths changed, so that every kind measures the
    same path. Trains the model if it is not there yet. The rule of thumb does not pass the gates
    (it is the gate): it is trained with --without-gates, only to measure.
    """
    folder = MODEL_DIR / kind
    folder.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load((PROJECT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    raw["model"].update(
        kind=kind,
        path=f"models/bench/{kind}/model.joblib",
        advice_path=f"models/bench/{kind}/advice.json",
        manifest_path=f"models/bench/{kind}/manifest.json",
    )
    raw["logs"] = f"models/bench/{kind}/logs/"
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    if not (folder / "manifest.json").exists():
        command = [sys.executable, "-m", "src.train", "--config", str(path)]
        if kind == "rule_of_thumb":
            command.append("--without-gates")
        subprocess.run(command, cwd=PROJECT, check=True, capture_output=True, timeout=1800)
    return path


def hash_table(table: pd.DataFrame) -> str:
    """A short hash of an advice, to see whether every repetition gave the same."""
    return hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()[:16]


def measure_core(
    config: Path, kind: str, name: str, workload_file: dict, warmup: int, measured: int
) -> list:
    """Measure run_job() in the process itself: warm up, then `measured` times."""
    cfg = load_config(config)
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    df = pd.read_csv(PROJECT / workload_file["file"])
    night = pd.Timestamp(workload_file["night"])
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    rows, reference = [], None
    for i in range(warmup + measured):
        timing = Timing()
        start = time.perf_counter_ns()
        try:
            table = run_job(df.copy(), model, settings, cfg, night, timing, as_of=as_of).advice
            status, output = "ok", hash_table(table)
        except Exception as error:  # noqa: BLE001 - a failed run is a measurement too
            status, output = f"fout: {type(error).__name__}", ""
        latency = (time.perf_counter_ns() - start) / 1e6
        reference = reference or output
        if i < warmup:
            continue
        result = timing.to_dict()
        rows.append(
            {
                "model": kind,
                "workload": name,
                "repetition": i - warmup,
                "latency_ms": round(latency, 3),
                "peak_rss_mb": result["peak_rss_mb"],
                "cpu_s": result["cpu_s"],
                "status": status,
                "output_valid": status == "ok" and output == reference,
                "n_bookings": workload_file["n_bookings"],
                "n_booking_nights": workload_file["n_booking_nights"],
                **{f"phase_{k}_ms": v for k, v in result["phases_ms"].items()},
            }
        )
    return rows


def measure_cli(config: Path, kind: str, name: str, workload_file: dict, repetitions: int) -> list:
    """Measure python -m src.predict as a new process, with time and peak memory."""
    rows, reference = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(repetitions):
            output, timings = Path(tmp) / f"a{i}.csv", Path(tmp) / f"m{i}.json"
            command = [
                sys.executable,
                "-m",
                "src.predict",
                str(PROJECT / workload_file["file"]),
                "--config",
                str(config),
                "--night",
                workload_file["night"],
                "--as-of",
                f"{pd.Timestamp(workload_file['night']) - pd.Timedelta(days=30):%Y-%m-%d}",
                "--output",
                str(output),
                "--metrics-json",
                str(timings),
            ]
            start = time.perf_counter_ns()
            run = subprocess.run(command, cwd=PROJECT, capture_output=True, timeout=600)
            latency = (time.perf_counter_ns() - start) / 1e6
            ok = run.returncode == 0 and output.exists()
            result = json.loads(timings.read_text(encoding="utf-8")) if ok else {}
            content = hashlib.sha256(output.read_bytes()).hexdigest()[:16] if ok else ""
            reference = reference or content
            rows.append(
                {
                    "model": kind,
                    "workload": name,
                    "repetition": i,
                    "latency_ms": round(latency, 3),
                    "startup_ms": round(latency - result.get("total_ms", 0), 3),
                    "peak_rss_mb": result.get("peak_rss_mb"),
                    "cpu_s": result.get("cpu_s"),
                    "status": "ok" if ok else f"exit {run.returncode}",
                    "output_valid": ok and content == reference,
                    "n_bookings": workload_file["n_bookings"],
                    "n_booking_nights": workload_file["n_booking_nights"],
                    **{f"phase_{k}_ms": v for k, v in result.get("phases_ms", {}).items()},
                }
            )
    return rows


def request(df: pd.DataFrame, workload_file: dict) -> dict:
    """The JSON body of POST /advice for a workload (see src/serving/api.py)."""
    bookings = json.loads(df.to_json(orient="records"))
    night = pd.Timestamp(workload_file["night"])
    as_of = night - pd.Timedelta(days=load_config()["label"]["horizon_days"])
    return {"night": f"{night:%Y-%m-%d}", "as_of": f"{as_of:%Y-%m-%d}", "bookings": bookings}


def measure_http(
    url: str, kind: str, name: str, workload_file: dict, warmup: int, measured: int
) -> list:
    """Measure POST /advice to a running API (local or in a container)."""
    import httpx

    df = pd.read_csv(PROJECT / workload_file["file"])
    body = json.dumps(request(df, workload_file))
    rows, reference = [], None
    with httpx.Client(base_url=url, timeout=120) as client:
        for i in range(warmup + measured):
            start = time.perf_counter_ns()
            try:
                response = client.post(
                    "/advice", content=body, headers={"content-type": "application/json"}
                )
                status = str(response.status_code)
                content = response.json() if response.status_code == 200 else {}
            except httpx.HTTPError as error:
                status, content = f"fout: {type(error).__name__}", {}
            latency = (time.perf_counter_ns() - start) / 1e6
            output = json.dumps(content.get("advice", []), sort_keys=True)
            reference = reference or output
            if i < warmup:
                continue
            rows.append(
                {
                    "model": kind,
                    "workload": name,
                    "repetition": i - warmup,
                    "latency_ms": round(latency, 3),
                    "server_ms": content.get("latency_ms"),
                    "status": "ok" if status == "200" else status,
                    "output_valid": status == "200" and output == reference,
                    "n_bookings": workload_file["n_bookings"],
                    "n_booking_nights": workload_file["n_booking_nights"],
                }
            )
    return rows


def write_raw(rows: list[dict], session: str, basis: dict) -> None:
    """Add to raw_runs.csv. If there are new columns, the file is rewritten with all columns."""
    OUT.mkdir(parents=True, exist_ok=True)
    time = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    new = pd.DataFrame([{"session": session, "time": time, **basis, **r} for r in rows])
    if RAW.exists():
        old = pd.read_csv(RAW, low_memory=False)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(RAW, index=False, quoting=csv.QUOTE_MINIMAL)


def bootstrap_p95(x: np.ndarray, seed: int = 42, repetitions: int = 2000) -> tuple[float, float]:
    """95 % interval of the p95, by resampling the measurements."""
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), size=(repetitions, len(x)))]
    p95 = np.percentile(draws, 95, axis=1)
    return float(np.percentile(p95, 2.5)), float(np.percentile(p95, 97.5))


def summarize_group(keys: list, key: tuple, group: pd.DataFrame, slo: dict) -> dict:
    """One row of the summary: latency (with an interval on the p95), memory, errors, SLO."""
    ok = group[group["status"] == "ok"]
    x = ok["latency_ms"].to_numpy(dtype=float)
    low, high = bootstrap_p95(x) if len(x) >= 10 else (np.nan, np.nan)
    rss = group["peak_rss_mb"].max() if "peak_rss_mb" in group else np.nan
    p95 = float(np.percentile(x, 95)) if len(x) else np.nan
    row = dict(zip(keys, key, strict=True))
    row.update(
        {
            "n": len(group),
            "n_bookings": int(group["n_bookings"].iloc[0]),
            "p50_ms": float(np.percentile(x, 50)) if len(x) else np.nan,
            "p95_ms": p95,
            "p95_low": low,
            "p95_high": high,
            "max_ms": float(x.max()) if len(x) else np.nan,
            "std_ms": float(x.std(ddof=1)) if len(x) > 1 else np.nan,
            "peak_rss_mb": rss,
            "failed": int((group["status"] != "ok").sum()),
            "invalid": int((~group["output_valid"].astype(bool)).sum()),
        }
    )
    if "phase_predict_ms" in ok:
        row["share_predict"] = float(ok["phase_predict_ms"].median() / ok["latency_ms"].median())
    row["slo_met"] = slo_met(row, p95, rss, slo)
    return row


def slo_met(row: dict, p95: float, rss: float, slo: dict) -> bool:
    """The SLO is for the normal workload: p95, peak memory, no errors, valid output."""
    return bool(
        row["workload"] == "normal"
        and p95 <= slo["p95_latency_ms"]
        and (np.isnan(rss) or rss <= slo["peak_rss_mb"])
        and row["failed"] == 0
        and row["invalid"] == 0
    )


def summary() -> pd.DataFrame:
    """Per session × target × model × workload × infrastructure: p50, p95 (95 % interval), max."""
    raw = pd.read_csv(RAW, low_memory=False)
    slo = BENCH["slo"]["normal"]
    keys = ["session", "target", "model", "workload", "cpus", "memory", "threads"]
    rows = [
        summarize_group(keys, key, group, slo) for key, group in raw.groupby(keys, dropna=False)
    ]
    table = pd.DataFrame(rows)
    table.to_csv(SUMMARY, index=False, float_format="%.3f")
    return table


def read_arguments(argv: list[str]) -> argparse.Namespace:
    """The options of python -m benchmarks.bench (see docs/softwaremetric.md)."""
    parser = argparse.ArgumentParser(description="Measure the software metric.")
    parser.add_argument("--targets", default="core,cli")
    parser.add_argument("--models", default="boosting")
    parser.add_argument("--workloads", default="smoke,normal,short_stay,long_stay,scale_10k")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--session", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--cpus", help="for http: the limit of the container, for the raw row")
    parser.add_argument("--memory", help="for http: the limit of the container")
    parser.add_argument("--warmup", type=int, default=BENCH["repetitions"]["warm"]["warmup"])
    parser.add_argument("--measured", type=int, default=BENCH["repetitions"]["warm"]["measured"])
    parser.add_argument("--fresh", type=int, default=BENCH["repetitions"]["fresh_process"])
    parser.add_argument("--summary", action="store_true")
    return parser.parse_args(argv)


def measure_target(
    target: str, args, config, kind: str, name: str, workload_file: dict
) -> tuple[list, dict]:
    """Measure one target (core, cli or http) and return the raw rows and the environment."""
    if target == "core":
        return measure_core(
            config, kind, name, workload_file, args.warmup, args.measured
        ), environment(target)
    if target == "cli":
        return measure_cli(config, kind, name, workload_file, args.fresh), environment(target)
    if target == "http":
        rows = measure_http(args.url, kind, name, workload_file, args.warmup, args.measured)
        infra = {"cpus": args.cpus or "host", "memory": args.memory or "host"}
        return rows, environment(target, infra)
    raise SystemExit(f"Onbekend doel {target!r}")


def main(argv: list[str]) -> None:
    """python -m benchmarks.bench: measure the requested targets, models and workloads, and
    summarise.
    """
    args = read_arguments(argv)
    if args.summary:
        sys.stdout.write(summary().to_string(index=False) + "\n")
        return
    all_bookings = workloads()
    for kind in args.models.split(","):
        config = bench_config(kind) if kind != "current" else PROJECT / "configs" / "default.yaml"
        for name in args.workloads.split(","):
            for target in args.targets.split(","):
                sys.stdout.write(f"{kind} · {name} · {target}\n")
                sys.stdout.flush()
                rows, basis = measure_target(target, args, config, kind, name, all_bookings[name])
                write_raw(rows, args.session, basis)
    table = summary()
    sys.stdout.write(table[table["session"] == args.session].to_string(index=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
