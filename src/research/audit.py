"""Controles op de data en het besliscontract, vóór er een model aan te pas komt.

python -m src.research.audit

Schrijft naar `<results>/audit/`:

environment.json       commit, Python en de versies van de bibliotheken (R0)
filter_waterfall.csv  hoeveel boekingen elk filter weghaalt, per hotel en aankomstjaar (R4)
contract.csv        boekingsgebonden (A) tegenover nachtgebonden (B) beslismoment (R2)
contract_night.csv  hetzelfde per hotel-nacht in de validatie en de test: hoeveel scheelt het?
coverage.csv         per hotel-nacht aan het begin van een periode: welk deel van de
                    portefeuille in de periode zit, en of de nacht meetelt (R5)

Geen enkele controle hier gebruikt een model. Ze gaan over wat er in de data zit en wat het
label betekent.
"""

import json
import logging

import numpy as np
import pandas as pd

from ..config import load_config
from ..data import arrival_date, clean, load_data, make_label, stop_on_error
from ..logbook import set_up_logging
from ..nights import coverage
from ..serving.manifest import commit, versions
from ..train import limits, splits

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)


def filter_waterfall(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per hotel en aankomstjaar: hoeveel boekingen overblijven na elk filter, in volgorde."""
    lines = cfg["cleaning"]
    nights = raw["stays_in_weekend_nights"] + raw["stays_in_week_nights"]
    steps = [
        ("ruwe export", pd.Series(True, index=raw.index)),
        (
            f"zonder {lines['excluded_deposit']}",
            raw["deposit_type"] != lines["excluded_deposit"],
        ),
        (
            f"adr tussen {lines['adr_min']} en {lines['adr_max']}",
            (raw["adr"] > lines["adr_min"]) & (raw["adr"] < lines["adr_max"]),
        ),
        ("minstens één nacht", nights > 0),
    ]
    clean_df = clean(raw, cfg)
    active = raw.index.isin(make_label(clean_df, cfg).index)
    steps.append((f"actief {cfg['label']['horizon_days']} dagen vóór aankomst", active))

    group = [raw["hotel"], raw["arrival_date_year"]]
    over = pd.Series(True, index=raw.index)
    rows = []
    for step, mask in steps:
        over = over & mask
        count = over.groupby(group).sum()
        for (hotel, year), number in count.items():
            rows.append({"step": step, "hotel": hotel, "year": year, "bookings": int(number)})
    out = pd.DataFrame(rows)
    total = out.groupby("step", sort=False)["bookings"].sum().reset_index()
    total[["hotel", "year"]] = ["both", "all_bookings"]
    out = pd.concat([out, total], ignore_index=True)
    begin = out[out["step"] == "ruwe export"].set_index(["hotel", "year"])["bookings"]
    out["share_over"] = out["bookings"] / out.set_index(["hotel", "year"]).index.map(begin)
    # Het label aan het einde, per hotel en jaar: verschuift het met de filters?
    label = make_label(clean_df, cfg)
    base_rate = label.groupby(["hotel", "arrival_date_year"])[cfg["target"]].mean()
    last = out["step"] == steps[-1][0]
    out.loc[last, "basiskans"] = [
        base_rate.get((h, j), label[cfg["target"]].mean())
        for h, j in zip(out.loc[last, "hotel"], out.loc[last, "year"], strict=True)
    ]
    return out


def booking_nights(clean_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Elke nacht van elke opgeschoonde boeking, met contract A en contract B.

    A, boekingsgebonden (wat het model doet): T = aankomst − horizon, voor alle nachten.
    B, nachtgebonden: T = die nacht − horizon. Een boeking telt in een nacht als ze op T
    geboekt is en dan nog niet geannuleerd. Label: daarna alsnog geannuleerd of no-show.
    """
    nights = (clean_df["stays_in_weekend_nights"] + clean_df["stays_in_week_nights"]).to_numpy()
    arrival = arrival_date(clean_df).to_numpy()
    booked = arrival - clean_df["lead_time"].to_numpy().astype("timedelta64[D]")
    status = pd.to_datetime(clean_df["reservation_status_date"], format="%Y-%m-%d").to_numpy()
    cancelled = (clean_df["reservation_status"] == "Canceled").to_numpy()
    label = (clean_df["reservation_status"] != "Check-Out").to_numpy()

    i = np.repeat(np.arange(len(clean_df)), nights)
    sequence = np.arange(len(i)) - np.repeat(np.cumsum(nights) - nights, nights)
    night = arrival[i] + sequence.astype("timedelta64[D]")
    horizon = np.timedelta64(cfg["label"]["horizon_days"], "D")

    def active(t: np.ndarray) -> np.ndarray:
        """Per boeking-nacht: geboekt op tijdstip t en dan nog niet geannuleerd."""
        return (booked[i] <= t) & ~(cancelled[i] & (status[i] <= t))

    return pd.DataFrame(
        {
            "hotel": clean_df["hotel"].to_numpy()[i],
            "night": night,
            "in_a": active(arrival[i] - horizon),
            "in_b": active(night - horizon),
            "label": label[i],
        }
    )


def contract(bn: pd.DataFrame) -> pd.DataFrame:
    """Hoeveel boeking-nachten en annulaties elk contract telt, en waar ze verschillen."""
    rows = []
    for name, mask in [
        ("A boekingsgebonden", bn["in_a"]),
        ("B nachtgebonden", bn["in_b"]),
        ("in beide", bn["in_a"] & bn["in_b"]),
        ("alleen A: na T(aankomst) en vóór T(nacht) geannuleerd", bn["in_a"] & ~bn["in_b"]),
        ("alleen B: geboekt na T(aankomst), vóór T(nacht)", bn["in_b"] & ~bn["in_a"]),
    ]:
        rows.append(
            {
                "selection": name,
                "booking_nights": int(mask.sum()),
                "cancellations": int((mask & bn["label"]).sum()),
            }
        )
    out = pd.DataFrame(rows)
    out["share_from_a"] = out["booking_nights"] / out.loc[0, "booking_nights"]
    return out


def contract_per_night(bn: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per periode en hotel: hoeveel het echte aantal annulaties per nacht verschilt tussen A en B.

    Vergelijk dat met de MAE van het model (rond 5): is het verschil klein, dan verklaart het
    contract de fout niet.
    """
    g = limits(cfg)
    per_night = (
        bn.assign(a=bn["in_a"] & bn["label"], b=bn["in_b"] & bn["label"])
        .groupby(["hotel", "night"])[["a", "b"]]
        .sum()
        .reset_index()
    )
    rows = []
    for period in ["validation", "test"]:
        part = per_night[per_night["night"].between(g[f"{period}_start"], g[f"{period}_end"])]
        for hotel, group in [*part.groupby("hotel"), ("both", part)]:
            rows.append(
                {
                    "period": period,
                    "hotel": hotel,
                    "nights": len(group),
                    "actual_a": group["a"].mean(),
                    "actual_b": group["b"].mean(),
                    "mean_abs_difference": (group["a"] - group["b"]).abs().mean(),
                    "max_abs_difference": int((group["a"] - group["b"]).abs().max()),
                }
            )
    return pd.DataFrame(rows)


def coverage_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """De dekking van de eerste drie weken van de validatie en de test, en wat meetelt."""
    g = limits(cfg)
    minimum = cfg["evaluation"]["min_coverage"]
    rows = []
    for period in ["validation", "test"]:
        begin, end = g[f"{period}_start"], g[f"{period}_end"]
        cover = coverage(df, begin, end)
        cover = cover[cover["night"] < begin + pd.Timedelta(days=21)].assign(period=period)
        rows.append(cover)
    out = pd.concat(rows, ignore_index=True)
    out["counted"] = out["coverage"] >= minimum
    return out[["period", "hotel", "night", "coverage", "counted"]]


@stop_on_error()
def main() -> None:
    """python -m src.research.audit: filterwaterval, contract A tegenover B, dekking per nacht."""
    cfg = load_config()
    set_up_logging(cfg, "audit")
    out = cfg["results"] / "audit"
    out.mkdir(parents=True, exist_ok=True)

    environment = {"commit": commit(), **versions()}
    (out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    logger.info("Commit %s, Python %s", environment["commit"], environment["python"])

    raw = load_data(cfg["data"]["path"])
    clean_df = clean(raw, cfg)
    df = make_label(clean_df, cfg)

    waterfall = filter_waterfall(raw, cfg)
    waterfall.round(4).to_csv(out / "filter_waterfall.csv", index=False)
    total = waterfall[waterfall["hotel"] == "both"]
    logger.info(
        "Filterwaterval (beide hotels)\n%s",
        total[["step", "bookings", "share_over"]].to_string(index=False),
    )

    bn = booking_nights(clean_df, cfg)
    c = contract(bn)
    c.round(4).to_csv(out / "contract.csv", index=False)
    logger.info("Contract A tegenover B\n%s", c.to_string(index=False))
    cn = contract_per_night(bn, cfg)
    cn.round(4).to_csv(out / "contract_night.csv", index=False)
    logger.info("Verschil per hotel-nacht\n%s", cn.round(2).to_string(index=False))

    cover = coverage_table(df, cfg)
    cover.to_csv(out / "coverage.csv", index=False, float_format="%.4f")
    away = cover[~cover["counted"]].groupby(["period", "hotel"]).size()
    logger.info("Weggelaten nachten (dekking < %s)\n%s", cfg["evaluation"]["min_coverage"], away)
    for name, part in splits(df, cfg).items():
        logger.info("  %-12s%7d boekingen", name, len(part))
    logger.info("Weggeschreven naar %s", out)


if __name__ == "__main__":
    main()
