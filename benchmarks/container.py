"""Metingen in de container (taken 5.2, 5.5, 5.6, 5.9): de softwaremetriek op vaste infrastructuur.

python -m benchmarks.container vergelijk          # multi-stage tegenover één stage (5.2)
python -m benchmarks.container sizing             # vCPU × geheugen × threads (5.6)
python -m benchmarks.container koudestart --n 20  # container start → eerste advies

Per meting een container met `docker run --cpus --memory`, dan:
- koude start: docker run → /health antwoordt → eerste POST /advice terug
- warm: 10 opwarm + N gemeten POST /advice op de normale workload (benchmarks/bench.py)
- uit de cgroup van de container: piekgeheugen (memory.peak) en CPU-seconden (cpu.stat) over
  de gemeten verzoeken, dus CPU-seconden per advies (de basis voor de kost, taak 5.9)
- 10 000 boekingen via de opdrachtregel in dezelfde limieten: gaat de container OOM?

Schrijft results/serving/*.csv en vult results/software/raw_runs.csv aan.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from benchmarks.bench import environment, measure_http, request, summary, workloads, write_raw

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "results" / "serving"
GATE = 7871


def docker(*args, check=True, **kwargs) -> subprocess.CompletedProcess:
    """Een docker-opdracht, met de uitvoer als tekst."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, **kwargs)


def start(image: str, cpus: str, memory: str, threads: str, name: str) -> None:
    """Start een API-container met CPU-, geheugen- en threadlimiet."""
    docker("rm", "-f", name, check=False)
    docker(
        "run", "-d", "--name", name, "-p", f"127.0.0.1:{GATE}:8000",
        f"--cpus={cpus}", f"--memory={memory}", f"--memory-swap={memory}",
        "-e", f"OMP_NUM_THREADS={threads}", "-e", f"OPENBLAS_NUM_THREADS={threads}",
        "-e", f"MKL_NUM_THREADS={threads}", image,
    )  # fmt: skip


def wait(url: str, tot: float = 120.0) -> float:
    """Wacht tot /health antwoordt; geef de wachttijd, of faal na `tot` seconden."""
    begin = time.perf_counter()
    while time.perf_counter() - begin < tot:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return time.perf_counter() - begin
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise TimeoutError("de container antwoordt niet")


def cgroup(name: str) -> dict:
    """Piekgeheugen en totale CPU-tijd van de container (cgroup v2)."""
    peak = docker("exec", name, "cat", "/sys/fs/cgroup/memory.peak", check=False).stdout.strip()
    stat = docker("exec", name, "cat", "/sys/fs/cgroup/cpu.stat").stdout
    usage = next(int(r.split()[1]) for r in stat.splitlines() if r.startswith("usage_usec"))
    return {"peak_mb": int(peak) / 2**20 if peak else np.nan, "cpu_s": usage / 1e6}


def body(name_workload: str) -> bytes:
    """Het verzoek van een workload, als bytes."""
    workload_file = workloads()[name_workload]
    return json.dumps(request(pd.read_csv(PROJECT / workload_file["file"]), workload_file)).encode()


def cold_start(image: str, n: int, cpus="1", memory="1g", threads="1") -> pd.DataFrame:
    """Tijd tot het eerste advies na het starten van een container, `n` keer."""
    content = body("normal")
    url = f"http://127.0.0.1:{GATE}"
    rows = []
    for i in range(n):
        name = "overbooking-koud"
        docker("rm", "-f", name, check=False)
        begin = time.perf_counter()
        start(image, cpus, memory, threads, name)
        tot_health = wait(url)
        response = httpx.post(
            f"{url}/advice",
            content=content,
            headers={"content-type": "application/json"},
            timeout=60,
        )
        total = time.perf_counter() - begin
        rows.append(
            {
                "image": image, "repetition": i, "cpus": cpus, "memory": memory,
                "start_tot_health_s": tot_health, "first_advice_s": total,
                "status": response.status_code,
            }
        )  # fmt: skip
        docker("rm", "-f", name, check=False)
    return pd.DataFrame(rows)


def warm(image: str, cpus: str, memory: str, threads: str, session: str, measured: int) -> dict:
    """Latency, geheugen en CPU van een opgewarmde container."""
    name = "overbooking-warm"
    start(image, cpus, memory, threads, name)
    url = f"http://127.0.0.1:{GATE}"
    wait(url)
    workload_file = workloads()["normal"]
    before = cgroup(name)
    rows = measure_http(url, image, "normal", workload_file, 10, measured)
    after = cgroup(name)
    write_raw(
        rows, session, environment("http", {"cpus": cpus, "memory": memory}) | {"threads": threads}
    )
    lat = np.array([r["latency_ms"] for r in rows if r["status"] == "ok"])
    docker("rm", "-f", name, check=False)
    return {
        "image": image, "cpus": cpus, "memory": memory, "threads": threads,
        "n": len(rows), "failed": sum(r["status"] != "ok" for r in rows),
        "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
        "peak_mb": after["peak_mb"],
        # CPU over opwarmen + meten, gedeeld door alle verzoeken
        "cpu_s_per_advice": (after["cpu_s"] - before["cpu_s"]) / (measured + 10),
    }  # fmt: skip


def scale_cli(image: str, cpus: str, memory: str, threads: str, workload: str) -> dict:
    """Een grote batch via de opdrachtregel in dezelfde limieten: OOM of niet."""
    workload_file = workloads()[workload]
    file = PROJECT / workload_file["file"]
    night = pd.Timestamp(workload_file["night"])
    begin = time.perf_counter()
    out = docker(
        "run", "--rm", f"--cpus={cpus}", f"--memory={memory}", f"--memory-swap={memory}",
        "-e", f"OMP_NUM_THREADS={threads}", "-v", f"{file.parent}:/input_data:ro",
        "--entrypoint", "python", image, "-m", "src.predict", f"/input_data/{file.name}",
        "--config", "configs/default.yaml", "--night", f"{night:%Y-%m-%d}",
        "--as-of", f"{night - pd.Timedelta(days=30):%Y-%m-%d}",
        check=False,
    )  # fmt: skip
    return {
        "workload": workload,
        "exitcode": out.returncode,
        "oom": out.returncode == 137,
        "duration_s": time.perf_counter() - begin,
    }


def compare(args) -> None:
    """Het slanke image tegenover het image uit één stage: grootte en latency."""
    rows = []
    for image in ("overbooking:local", "overbooking:single"):
        size = int(docker("image", "inspect", "-f", "{{.Size}}", image).stdout.strip())
        w = warm(image, "1", "1g", "1", "phase5_container", args.measured)
        k = cold_start(image, args.n)
        k.to_csv(OUT / f"cold_start_{image.split(':')[1]}.csv", index=False, float_format="%.3f")
        rows.append(
            {
                **w,
                "image_mb": size / 2**20,
                "cold_start_p50_s": k["first_advice_s"].median(),
                "cold_start_max_s": k["first_advice_s"].max(),
                "health_p50_s": k["start_tot_health_s"].median(),
            }
        )
        sys.stdout.write(json.dumps(rows[-1]) + "\n")
        sys.stdout.flush()
    pd.DataFrame(rows).to_csv(OUT / "container.csv", index=False, float_format="%.3f")
    summary()


def sizing(args) -> None:
    """Latency en CPU bij verschillende combinaties van CPU, geheugen en threads."""
    combinations = [("0.5", "512m", "1"), ("1", "512m", "1"), ("1", "1g", "1"), ("2", "1g", "1"),
                   ("2", "1g", "2"), ("2", "2g", "2")]  # fmt: skip
    rows = []
    for cpus, memory, threads in combinations:
        w = warm("overbooking:local", cpus, memory, threads, "phase5_sizing", args.measured)
        large = scale_cli("overbooking:local", cpus, memory, threads, "scale_10k")
        large = scale_cli("overbooking:local", cpus, memory, threads, "scale_100k")
        rows.append(
            {
                **w,
                "cli_10k_s": large["duration_s"],
                "exit_10k": large["exitcode"],
                "oom_10k": large["oom"],
                "cli_100k_s": large["duration_s"],
                "exit_100k": large["exitcode"],
                "oom_100k": large["oom"],
            }
        )
        sys.stdout.write(json.dumps(rows[-1]) + "\n")
        sys.stdout.flush()
    pd.DataFrame(rows).to_csv(OUT / "sizing.csv", index=False, float_format="%.4f")
    summary()


def main(argv: list[str]) -> None:
    """python -m benchmarks.container: vergelijk, sizing of koudestart."""
    parser = argparse.ArgumentParser(description="Metingen in de container.")
    parser.add_argument("task", choices=["compare", "sizing", "cold_start"])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--measured", type=int, default=200)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.task == "compare":
        compare(args)
    elif args.task == "sizing":
        sizing(args)
    else:
        cold_start("overbooking:local", args.n).to_csv(OUT / "cold_start.csv", index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
