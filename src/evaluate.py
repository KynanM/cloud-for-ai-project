"""The models side by side, per hotel-night, on the validation set and on the test set.

python -m src.evaluate

For every variant (rule of thumb, logreg and boosting, the last two with and without country):

1. fit on the training set, predict on the validation set. That is where the choice is made, and
   where the spread factor per hotel is estimated
2. fit again on the retraining set, measure once on the test set, with the factor from the
   validation set. Nothing is chosen on the test set

Writes to the folder `results` from the config: evaluation.csv, groups.csv, profit_curve.csv,
profit_curve.png and calibration.png. This module calculates; the drawing is in src/figures.py.
"""

import copy
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .config import load_config
from .data import load_data, prepare, stop_on_error
from .logbook import set_up_logging
from .nights import (
    assess,
    capacity,
    dispersion_factor,
    occupancy,
)
from .probabilities import predict_probabilities
from .train import build_pipeline, complete_nights, features_and_label, limits, splits

# With `python -m` this module is called "__main__". __spec__.name keeps the real name, so the
# log lines always say which module they come from.
logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

# (kind, country). The order is also that of the colors in the charts (src/figures.py).
VARIANTS = [
    ("rule_of_thumb", False),
    ("logreg", False),
    ("boosting", False),
    ("logreg", True),
    ("boosting", True),
]


def name(kind: str, country: bool) -> str:
    """The name of a variant in the tables and charts, e.g. "boosting without country"."""
    return kind if kind == "rule_of_thumb" else f"{kind} {'with' if country else 'without'} country"


def with_variant(cfg: dict, kind: str, country: bool) -> dict:
    """A copy of the config with another model and the country on or off; `cfg` is not changed."""
    new = copy.deepcopy(cfg)
    new["model"]["kind"] = kind
    new["features"]["use_country"] = country
    return new


def per_hotel(metric, y: np.ndarray, p: np.ndarray, hotels: np.ndarray, h: str) -> float:
    """`metric(y, p)` for one hotel, or over both together if `h` is "both"."""
    if h == "both":
        return metric(y, p)
    return metric(y[hotels == h], p[hotels == h])


# Per period: what to fit on and what to measure on
PERIODS = [("validation", "training", "validation"), ("test", "retraining", "test")]


def per_group(measure: pd.DataFrame, y: np.ndarray, p: np.ndarray, period: str, model: str) -> list:
    """Predicted against actual for Portuguese bookings and the rest: the check on the country."""
    prt = (measure["country"] == "PRT").to_numpy()
    return [
        {
            "period": period,
            "model": model,
            "group": group,
            "bookings": int(mask.sum()),
            "predicted": p[mask].sum(),
            "actual": int(y[mask].sum()),
            "predicted_actual": p[mask].sum() / y[mask].sum(),
        }
        for group, mask in [("PRT", prt), ("rest", ~prt)]
    ]


def evaluate_variant(
    df: pd.DataFrame, parts: dict, c: dict, cap: dict, occupied: pd.DataFrame, model_name: str
) -> tuple[list, list, dict]:
    """One variant on validation and test; the spread factor comes from the validation set.

    Returns the assessments, the check per group and what the charts need.
    """
    g = limits(c)
    rows, groups, outcome = [], [], {}
    for period, learn, measure in PERIODS:
        model = build_pipeline(c).fit(*features_and_label(parts[learn], c))
        p = predict_probabilities(model, parts[measure], c)
        begin, end = g[f"{period}_start"], g[f"{period}_end"]
        nights = complete_nights(parts[measure], p, begin, end, c, df)
        if period == "validation":
            factor = dispersion_factor(nights)
        y = parts[measure][c["target"]].to_numpy()
        table = assess(nights, factor, cap, occupied, c)
        table["factor"] = table["hotel"].map(factor)
        # Diagnostics per booking: not the ML metric from part 1. Per hotel, and on the row "both"
        # over both hotels together.
        hotels = parts[measure]["hotel"].to_numpy()
        table["auc"] = [per_hotel(roc_auc_score, y, p, hotels, h) for h in table["hotel"]]
        table["brier"] = [per_hotel(brier_score_loss, y, p, hotels, h) for h in table["hotel"]]
        rows.append(table.assign(period=period, model=model_name))
        groups += per_group(parts[measure], y, p, period, model_name)
        outcome[period] = {"y": y, "p": p, "nights": nights}
    outcome["factor"] = factor
    return rows, groups, outcome


def evaluate(df: pd.DataFrame, raw: pd.DataFrame, cfg: dict) -> dict:
    """All variants, both periods. Returns the tables and what the charts need."""
    parts = splits(df, cfg)
    occupied = occupancy(raw)
    cap = capacity(occupied, limits(cfg)["training_end"], cfg["advice"]["capacity_percentile"])
    rows, groups, per_variant = [], [], {}
    for kind, country in VARIANTS:
        r, gr, per_variant[(kind, country)] = evaluate_variant(
            df, parts, with_variant(cfg, kind, country), cap, occupied, name(kind, country)
        )
        rows += r
        groups += gr
    order = ["period", "model", "hotel"]
    table = pd.concat(rows, ignore_index=True)
    table = table[order + [k for k in table.columns if k not in order]]
    return {
        "table": table,
        "groups": pd.DataFrame(groups),
        "per_variant": per_variant,
        "cap": cap,
        "occupied": occupied,
    }


def confidences_profit_curve(cfg: dict) -> np.ndarray:
    """The confidences for the profit curve, from `advice.profit_curve`. Both ends inclusive."""
    w = cfg["advice"]["profit_curve"]
    # Half a step past the end, so the end is always included despite rounding.
    return np.round(np.arange(w["from"], w["to"] + w["step"] / 2, w["step"]), 3)


def profit_curve(outcome: dict, cfg: dict, confidences: np.ndarray) -> pd.DataFrame:
    """€ per fully booked night (both hotels) at every confidence, per variant without country."""
    rows = []
    for (kind, country), u in outcome["per_variant"].items():
        if country:
            continue
        for period in ["validation", "test"]:
            for z in confidences:
                t = assess(
                    u[period]["nights"], u["factor"], outcome["cap"], outcome["occupied"], cfg, z
                )
                both = t[t["hotel"] == "both"].iloc[0]
                rows.append(
                    {
                        "period": period,
                        "kind": kind,
                        "confidence": z,
                        "euro": both["euro_per_full_night"],
                    }
                )
    return pd.DataFrame(rows)


def show(table: pd.DataFrame, period: str) -> None:
    """Log the comparison table of one period, with short column names."""
    columns = {
        "model": "model",
        "hotel": "hotel",
        "mae": "MAE",
        "bias": "bias",
        "predicted_actual": "voorsp/actual",
        "too_many": "nights c<k",
        "mean_k": "mean k",
        "full_nights": "full n.",
        "euro_per_full_night": "€/full n.",
        "walked": "walked.",
        "factor": "factor",
    }
    part = table[table["period"] == period][list(columns)].rename(columns=columns)
    head = period.upper() + ("" if period == "validation" else " (only reported)")
    logger.info("%s\n%s", head, part.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


@stop_on_error()
def main() -> None:
    """python -m src.evaluate: all variants side by side, tables and figures to results/."""
    cfg = load_config()
    set_up_logging(cfg, "evaluate")
    raw = load_data(cfg["data"]["path"])
    df = prepare(raw, cfg)
    outcome = evaluate(df, raw, cfg)
    table, groups = outcome["table"], outcome["groups"]

    logger.info("Capacity: %s", ", ".join(f"{h} {c:.0f}" for h, c in outcome["cap"].items()))
    for period in ["validation", "test"]:
        show(table, period)

    val = groups[groups["period"] == "validation"]
    per_group = val.pivot(index="model", columns="group", values="predicted_actual").round(2)
    logger.info("Predicted/actual per group (validation)\n%s", per_group.to_string())

    confidence = cfg["advice"]["confidence"]
    curve = profit_curve(outcome, cfg, confidences_profit_curve(cfg))
    logger.info("Highest point of the profit curve")
    for (period, kind), line in curve.groupby(["period", "kind"], sort=False):
        top = line.loc[line["euro"].idxmax()]
        at = line.loc[(line["confidence"] - confidence).abs().idxmin(), "euro"]
        logger.info(
            "  %-10s%-12stop at %.3f: € %.0f, at %.2f: € %.0f",
            period,
            kind,
            top["confidence"],
            top["euro"],
            confidence,
            at,
        )

    out = cfg["results"]
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "evaluation.csv", index=False)
    groups.round(4).to_csv(out / "groups.csv", index=False)
    curve.round(4).to_csv(out / "profit_curve.csv", index=False)
    # Imported here: whoever only needs VARIANTS or with_variant() does not load Matplotlib.
    from .figures import draw_calibration, draw_profit_curve

    draw_profit_curve(curve, confidence, out / "profit_curve.png")
    draw_calibration(outcome, out / "calibration.png")
    logger.info("Results written to %s", out)


if __name__ == "__main__":
    main()
