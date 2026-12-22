"""De dagelijkse batchjob via docker compose (taken 5.4 en 5.5, variant A).

python -m benchmarks.batchjob --nights 10

Maakt voor tien nachten uit de testperiode de export van die ochtend (input_data/<nacht>.csv, zonder
label) en draait per nacht `docker compose --profile job run --rm advice-job ...`: een vers
container per advies, zoals een geplande taak elke ochtend zou doen. Meet de doorlooptijd van
de hele job (container starten, model laden, advies, schrijven) en controleert de uitvoer.
Schrijft results/serving/batchjob.csv.
"""

import argparse
import json
import subprocess
import sys
import time

import pandas as pd

from src import schema
from src.config import PROJECT, load_config
from src.data import arrival_date, load_data, prepare, stop_on_error
from src.train import limits

OUT = PROJECT / "results" / "serving" / "batchjob.csv"


@stop_on_error()
def main(argv: list[str]) -> pd.DataFrame:
    """python -m benchmarks.batchjob: de adviesjob via compose, voor een reeks nachten."""
    parser = argparse.ArgumentParser(description="De batchjob via docker compose.")
    parser.add_argument("--nights", type=int, default=10)
    args = parser.parse_args(argv)
    cfg = load_config()
    df = prepare(load_data(cfg["data"]["path"]), cfg)
    g = limits(cfg)
    arrival = arrival_date(df)
    departure = arrival + pd.to_timedelta(
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"], unit="D"
    )
    input_data, output = PROJECT / "input_data", PROJECT / "output"
    input_data.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    nights = pd.date_range(g["test_start"], g["test_end"], periods=args.nights).normalize()
    rows = []
    for night in nights:
        part = df[(arrival <= night) & (night < departure)][list(schema.INPUT_DATA.columns)]
        name = f"{night:%Y-%m-%d}"
        part.to_csv(input_data / f"{name}.csv", index=False)
        as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
        command = [
            "docker", "compose", "--profile", "job", "run", "--rm", "advice-job",
            f"input_data/{name}.csv", "--night", name, "--as-of", f"{as_of:%Y-%m-%d}",
            "--output", f"output/{name}.csv", "--metrics-json", f"output/{name}.json",
        ]  # fmt: skip
        start = time.perf_counter()
        run = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True)
        duration = time.perf_counter() - start
        advice = output / f"{name}.csv"
        ok = run.returncode == 0 and advice.exists()
        if ok:
            schema.ADVICE.validate(pd.read_csv(advice, parse_dates=["night"]))
        timings = json.loads((output / f"{name}.json").read_text()) if ok else {}
        rows.append(
            {
                "night": name,
                "bookings": len(part),
                "exitcode": run.returncode,
                "advice_valid": ok,
                "job_s": duration,
                "within_container_ms": timings.get("total_ms"),
                "peak_rss_mb": timings.get("peak_rss_mb"),
            }
        )
        sys.stdout.write(json.dumps(rows[-1]) + "\n")
        sys.stdout.flush()
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.3f")
    return table


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
