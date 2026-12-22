"""Vaste, controleerbare workloads voor de softwaremetriek. Zie docs/softwaremetric.md.

python -m benchmarks.workloads
python -m benchmarks.workloads --only smoke,normaal

Elke workload is een geldige portefeuille voor de adviesnacht uit configs/benchmark.yaml:
boekingen uit de testperiode die actief zijn op hun beslismoment, zonder label. De aankomst wordt
zo verschoven dat het verblijf de adviesnacht bevat; lead time, verblijfsduur en de andere
kenmerken blijven wat ze waren. De grootte van "normaal" is gemeten, niet gekozen: de mediaan van
de echte portefeuille van één nacht (beide hotels) over de testperiode.

Schrijft benchmarks/workloads/<naam>.csv (niet gecommit) en results/software/workloads.json
(gecommit, met de sha256 van elk bestand: twee keer genereren geeft dezelfde hashes).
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
    """De SHA-256 van een bestand, zodat een meting naar haar invoer verwijst."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portfolio_size(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Per nacht van de testperiode: het aantal actieve boekingen dat er verblijft, beide hotels.

    Alleen de nachten waarvan de portefeuille volledig is (`evaluation.min_coverage`), zoals in de
    evaluatie: de eerste nachten van de periode missen de gasten die eerder aankwamen.
    """
    g = limits(cfg)
    test = splits(df, cfg)["test"]
    nights = per_night(test, np.zeros(len(test)), cfg, g["test_start"], g["test_end"])
    nights = only_complete(
        nights, coverage(df, g["test_start"], g["test_end"]), cfg["evaluation"]["min_coverage"]
    )
    return nights.groupby("night")["bookings"].sum()


def without_label(part: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """De boekingen zonder label en afloop, zoals bij een echt verzoek."""
    away = [k for k in [*LABELS, cfg["target"]] if k in part.columns]
    return part.drop(columns=away).reset_index(drop=True)


def shift_to(part: pd.DataFrame, night: pd.Timestamp, rng) -> pd.DataFrame:
    """Leg de aankomst zo dat het verblijf de nacht bevat, hoogstens 29 dagen ervoor.

    Zo blijft elke boeking geldig voor contract A: aankomst − lead_time ≤ nacht − 30, want de
    lead time is minstens 30 (actief op het beslismoment).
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
    """De boekingen van één workload: een steekproef uit de test, verschoven naar de adviesnacht.

    Elke workload heeft een eigen generator: een workload toevoegen verandert de andere niet.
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
    """Wat in workloads.json over één workload staat: bestand, nacht, omvang, hotels en hash."""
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
    """Maak de workloads uit configs/benchmark.yaml (of de genoemde) en geef het overzicht."""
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
    """python -m benchmarks.workloads: maak de workloads en schrijf workloads.json."""
    parser = argparse.ArgumentParser(description="Maak de workloads voor de softwaremetriek.")
    parser.add_argument("--only", help="komma-gescheiden namen, bv. smoke,normaal")
    args = parser.parse_args(argv)
    only = args.only.split(",") if args.only else None
    overview = make(only)
    if only is None:
        OVERVIEW.parent.mkdir(parents=True, exist_ok=True)
        OVERVIEW.write_text(json.dumps(overview, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.stdout.write(json.dumps(overview, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
