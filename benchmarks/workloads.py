"""Fixed, checkable workloads for the software metric. See docs/softwaremetric.md.

python -m benchmarks.workloads
python -m benchmarks.workloads --only smoke,normal

Every workload is a valid portfolio for the advice night in configs/benchmark.yaml: bookings from
the test period that are active on their decision date, without a label. The arrival is shifted so
that the stay includes the advice night; lead time, length of stay and the other properties stay
what they were. The size of "normal" was measured, not chosen: the median of the real portfolio of
one night (both hotels) over the test period.

Writes benchmarks/workloads/<name>.csv (not committed) and results/software/workloads.json
(committed, with the sha256 of each file: generating twice gives the same hashes).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import PROJECT, load_config
from src.data import arrival_date, load_data, prepare, stop_on_error
from src.nights import coverage, only_complete, per_night
from src.train import limits, splits

MAP = PROJECT / "benchmarks" / "workloads"
OVERVIEW = PROJECT / "results" / "software" / "workloads.json"
LABELS = ["reservation_status", "reservation_status_date", "is_canceled"]


def load_bench_config(path: str | Path = PROJECT / "configs" / "benchmark.yaml") -> dict:
    """Lees configs/benchmark.yaml."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    """The SHA-256 of a file, so that a measurement refers to its input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portfolio_size(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Per night of the test period: the number of active bookings that stay there, both hotels.

    Only the nights with a complete portfolio (`evaluation.min_coverage`), as in the evaluation: the
    first nights of the period miss the guests who arrived earlier.
    """
    g = limits(cfg)
    test = splits(df, cfg)["test"]
    nights = per_night(test, np.zeros(len(test)), cfg, g["test_start"], g["test_end"])
    nights = only_complete(
        nights, coverage(df, g["test_start"], g["test_end"]), cfg["evaluation"]["min_coverage"]
    )
    return nights.groupby("night")["bookings"].sum()


def without_label(part: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The bookings without label and outcome, as in a real request."""
    away = [k for k in [*LABELS, cfg["target"]] if k in part.columns]
    return part.drop(columns=away).reset_index(drop=True)


def shift_to(part: pd.DataFrame, night: pd.Timestamp, rng) -> pd.DataFrame:
    """Place the arrival so that the stay includes the night, at most 29 days before it.

    Every booking then stays valid for contract A: arrival − lead_time ≤ night − 30, because the
    lead time is at least 30 (active on the decision date).
    """
    out = part.copy()
    stay = (out["stays_in_weekend_nights"] + out["stays_in_week_nights"]).to_numpy()
    shift = rng.integers(0, np.minimum(stay, 30))
    arrival = night - pd.to_timedelta(shift, unit="D")
    out["arrival_date_year"] = arrival.year
    out["arrival_date_month"] = arrival.month_name()
    out["arrival_date_day_of_month"] = arrival.day
    if "arrival_date_week_number" in out.columns:
        out["arrival_date_week_number"] = arrival.isocalendar().week.to_numpy()
    return out


def trek_workload(name: str, spec: dict, source, stay, median: int, night, bench: dict):
    """The bookings of one workload: a sample from the test, shifted to the advice night.

    Every workload has its own generator: adding a workload does not change the others.
    """
    n = median if spec["n"] == "median" else int(spec["n"])
    mask = pd.Series(True, index=source.index)
    if "nights_max" in spec:
        mask &= stay <= spec["nights_max"]
    if "nights_min" in spec:
        mask &= stay >= spec["nights_min"]
    pool = source[mask]
    own = np.random.default_rng([bench["seed"], sum(map(ord, name))])
    chosen = own.choice(len(pool), size=n, replace=n > len(pool))
    return shift_to(pool.iloc[chosen].reset_index(drop=True), night, own)


def describe(path: Path, part: pd.DataFrame, working_night) -> dict:
    """What workloads.json says about one workload: file, night, size, hotels and hash."""
    nights = part["stays_in_weekend_nights"] + part["stays_in_week_nights"]
    return {
        "file": str(path.relative_to(PROJECT)).replace("\\", "/"),
        "night": f"{working_night:%Y-%m-%d}",
        "n_bookings": int(len(part)),
        "n_booking_nights": int(nights.sum()),
        "mean_stay": round(float(nights.mean()), 2),
        "hotels": part["hotel"].value_counts().to_dict(),
        "sha256": sha256(path),
    }


def make(only: list[str] | None = None) -> dict:
    """Make the workloads from configs/benchmark.yaml (or the ones named) and return the
    overview.
    """
    cfg = load_config()
    bench = load_bench_config()
    night = pd.Timestamp(bench["night"])
    df = prepare(load_data(cfg["data"]["path"]), cfg)
    source = without_label(splits(df, cfg)["test"], cfg)
    stay = source["stays_in_weekend_nights"] + source["stays_in_week_nights"]
    size = portfolio_size(df, cfg)
    median = int(size.median())
    MAP.mkdir(parents=True, exist_ok=True)
    overview = {
        "night": f"{night:%Y-%m-%d}",
        "seed": bench["seed"],
        "portfolio_per_night": {
            "nights": int(len(size)),
            "median": median,
            "p10": int(size.quantile(0.10)),
            "p90": int(size.quantile(0.90)),
            "max": int(size.max()),
        },
        "workloads": {},
    }
    for name, spec in bench["workloads"].items():
        if only and name not in only:
            continue
        if spec.get("source") == "example":
            part = load_data(cfg["data"]["example"], validate_with=None)
            working_night = arrival_date(part).min()
        else:
            part = trek_workload(name, spec, source, stay, median, night, bench)
            working_night = night
        path = MAP / f"{name}.csv"
        part.to_csv(path, index=False)
        overview["workloads"][name] = describe(path, part, working_night)
    return overview


@stop_on_error()
def main(argv: list[str]) -> None:
    """python -m benchmarks.workloads: make the workloads and write workloads.json."""
    parser = argparse.ArgumentParser(description="Make the workloads for the software metric.")
    parser.add_argument("--only", help="comma-separated names, e.g. smoke,normal")
    args = parser.parse_args(argv)
    only = args.only.split(",") if args.only else None
    overview = make(only)
    if only is None:
        OVERVIEW.parent.mkdir(parents=True, exist_ok=True)
        OVERVIEW.write_text(json.dumps(overview, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.stdout.write(json.dumps(overview, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
