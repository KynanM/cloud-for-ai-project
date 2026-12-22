"""From probabilities per booking to the advice per hotel-night, and what that advice yields.

The decision is made per night: how many extra rooms may the hotel sell? A booking therefore counts
in every night of its stay. The label stays anchored on the arrival: a booking that cancels frees
all its nights. That is a simplification, because the decision date is 30 days before the arrival
and not 30 days before every night.

Per hotel-night:

- expected   the sum of the probabilities: the expected number of cancellations
- variance   the sum of p × (1 - p): the spread, if bookings cancel independently
- actual     the real number of cancellations

Bookings do not cancel independently: a group cancels together. The spread is therefore multiplied
by a factor that is estimated per hotel on the validation set.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import arrival_date


def _expanded(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per booking-night: the position of the booking in `df`, and the date of the night."""
    nights = (df["stays_in_weekend_nights"] + df["stays_in_week_nights"]).to_numpy()
    booking = np.repeat(np.arange(len(df)), nights)
    sequence = np.arange(len(booking)) - np.repeat(np.cumsum(nights) - nights, nights)
    night = arrival_date(df).to_numpy()[booking] + sequence.astype("timedelta64[D]")
    return booking, night


def per_night(
    part: pd.DataFrame, probabilities: np.ndarray, cfg: dict, begin=None, end=None
) -> pd.DataFrame:
    """One row per hotel-night, only the nights between begin and end (inclusive).

    The first nights of a period miss the bookings that arrived before the period and still stay.
    Their portfolio is incomplete: the advice is then too low, and the night can still count as
    fully booked. See `coverage()` and `only_complete()`: the evaluation leaves those nights out.
    At prediction time there is no label, and the column `actual` is missing.

    One night (begin == end, as in an advice) takes a faster route that does not expand every
    stay (E9): the same output, tested in tests/test_nights.py.
    """
    if begin is not None and end is not None and pd.Timestamp(begin) == pd.Timestamp(end):
        return _one_night(part, probabilities, cfg, begin)
    return _all_nights(part, probabilities, cfg, begin, end)


def _all_nights(
    part: pd.DataFrame, probabilities: np.ndarray, cfg: dict, begin, end
) -> pd.DataFrame:
    """Expand every stay to booking-nights, filter on the period and count per hotel-night."""
    booking, night = _expanded(part)
    rows = _rows(part, probabilities, cfg, booking, night)
    if begin is not None:
        rows = rows[rows["night"] >= pd.Timestamp(begin)]
    if end is not None:
        rows = rows[rows["night"] <= pd.Timestamp(end)]
    return _count(rows, cfg["target"] in part.columns)


def _one_night(part: pd.DataFrame, probabilities: np.ndarray, cfg: dict, night) -> pd.DataFrame:
    """Same output as `_all_nights(begin=night, end=night)`, without expanding every stay.

    For one advice night it is enough to pick the bookings whose stay includes that night:
    arrival ≤ night < arrival + number of nights. Tested for equality in tests/test_nights.py;
    measured in results/software/e9_aggregation.csv.
    """
    arrival = arrival_date(part).to_numpy()
    stay = (part["stays_in_weekend_nights"] + part["stays_in_week_nights"]).to_numpy()
    target_night = np.datetime64(pd.Timestamp(night)).astype(arrival.dtype)
    within = (arrival <= target_night) & (target_night < arrival + stay.astype("timedelta64[D]"))
    booking = np.flatnonzero(within)
    rows = _rows(part, probabilities, cfg, booking, np.full(len(booking), target_night))
    return _count(rows, cfg["target"] in part.columns)


def _rows(part, probabilities, cfg: dict, booking: np.ndarray, night: np.ndarray) -> pd.DataFrame:
    """One row per booking-night: hotel, night, probability, variance, price, label (if known)."""
    p = np.asarray(probabilities, dtype=float)[booking]
    rows = pd.DataFrame(
        {
            "hotel": part["hotel"].to_numpy()[booking],
            "night": night,
            "expected": p,
            "variance": p * (1 - p),
            "adr": part["adr"].to_numpy()[booking],
        }
    )
    if cfg["target"] in part.columns:
        rows["actual"] = part[cfg["target"]].to_numpy()[booking]
    return rows


def _count(rows: pd.DataFrame, with_label: bool) -> pd.DataFrame:
    """Per hotel-night: sum of probabilities, variances and labels, mean price, booking count."""
    totals = {"expected": ("expected", "sum"), "variance": ("variance", "sum")}
    if with_label:
        totals["actual"] = ("actual", "sum")
    return (
        rows.groupby(["hotel", "night"])
        .agg(**totals, adr=("adr", "mean"), bookings=("expected", "size"))
        .reset_index()
    )


def coverage(all_bookings: pd.DataFrame, begin, end) -> pd.DataFrame:
    """Per hotel-night between begin and end: which share of the portfolio is in the period.

    `all_bookings` are all bookings that are active at their decision date, from all periods. A
    booking that arrived before `begin` and still stays belongs to the portfolio of that night, but
    is not in the period. Coverage 1: the night is complete. Only arrival dates and length of stay
    are used, never the label.
    """
    booking, night = _expanded(all_bookings)
    rows = pd.DataFrame(
        {
            "hotel": all_bookings["hotel"].to_numpy()[booking],
            "night": night,
            "within": arrival_date(all_bookings).to_numpy()[booking]
            >= np.datetime64(pd.Timestamp(begin)),
        }
    )
    rows = rows[rows["night"].between(pd.Timestamp(begin), pd.Timestamp(end))]
    return rows.groupby(["hotel", "night"])["within"].mean().rename("coverage").reset_index()


def only_complete(nights: pd.DataFrame, cover: pd.DataFrame, minimum: float) -> pd.DataFrame:
    """Drop the hotel-nights of which less than `minimum` of the portfolio is in the period.

    A night without coverage data counts as complete: nobody from before the period stays then.
    """
    n = nights.merge(cover, on=["hotel", "night"], how="left").fillna({"coverage": 1.0})
    return n[n["coverage"] >= minimum].drop(columns="coverage").reset_index(drop=True)


def occupancy(raw: pd.DataFrame) -> pd.DataFrame:
    """Occupied rooms per hotel-night: every booking that checked out, from the whole raw export.

    Non Refund bookings and bookings made less than 30 days ahead occupy a room too. Hence the raw
    export and not the training set.
    """
    checked_out = raw[raw["reservation_status"] == "Check-Out"]
    booking, night = _expanded(checked_out)
    rows = pd.DataFrame({"hotel": checked_out["hotel"].to_numpy()[booking], "night": night})
    return rows.groupby(["hotel", "night"]).size().rename("occupied").reset_index()


def capacity(occupied: pd.DataFrame, until, percentile: float) -> dict[str, float]:
    """The capacity per hotel: a high percentile of the occupied rooms, up to a date.

    The maximum would follow one outlier. The dataset does not say how many rooms there are.
    """
    before = occupied[occupied["night"] <= pd.Timestamp(until)]
    return before.groupby("hotel")["occupied"].quantile(percentile).to_dict()


def dispersion_factor(nights: pd.DataFrame) -> dict[str, float]:
    """Per hotel: how much wider the real spread is than that of independent cancellations.

    The square root of the mean of (actual - expected)² / variance. With independent cancellations
    and well calibrated probabilities that is 1. Never below 1: narrower than independent
    cancellations is not credible, and the factor is a safety margin.
    """
    usable = nights[nights["variance"] > 0]
    ratio = (usable["actual"] - usable["expected"]) ** 2 / usable["variance"]
    return {
        hotel: max(1.0, float(np.sqrt(group.mean())))
        for hotel, group in ratio.groupby(usable["hotel"])
    }


def advice(expected, variance, factor, confidence: float, maximum) -> np.ndarray:
    """k: the largest number for which P(at least k cancellations) >= confidence.

    Normal approximation with continuity correction: P(X >= k) = 1 - Φ((k - 0.5 - µ) / σ).
    That is >= confidence as long as k <= µ + 0.5 - z × σ, with z = Φ⁻¹(confidence).
    Never below 0, never above the maximum per night.
    """
    sigma = np.asarray(factor) * np.sqrt(np.asarray(variance, dtype=float))
    k = np.floor(np.asarray(expected, dtype=float) + 0.5 - norm.ppf(confidence) * sigma)
    return np.clip(k, 0, maximum).astype(int)


def with_advice(
    nights: pd.DataFrame,
    factor: dict[str, float],
    cap: dict[str, float],
    cfg: dict,
    confidence: float | None = None,
) -> pd.DataFrame:
    """Add the maximum and the advice k to every hotel-night. The same rule for evaluation and
    prediction, so what is evaluated is also what the hotel gets to see.
    """
    a = cfg["advice"]
    confidence = a["confidence"] if confidence is None else confidence
    # Without a maximum (max_share: null) the only limit is the capacity itself: more rooms than
    # the hotel has can never become free.
    share = 1.0 if a["max_share"] is None else a["max_share"]
    out = nights.copy()
    out["maximum"] = np.floor(share * out["hotel"].map(cap)).astype(int)
    out["k"] = advice(
        out["expected"], out["variance"], out["hotel"].map(factor), confidence, out["maximum"]
    )
    return out


def profit(k, actual, adr, r: float, w: float) -> np.ndarray:
    """The euro proxy: what k extra sold rooms yield, in euro.

    Every room that really becomes free yields r × adr. Every guest too many costs w × adr: they
    have to be walked to another hotel. The k-th room pays off as long as
    P(at least k cancellations) >= w / (r + w).

    A proxy, not realised profit. It only holds if the night is exactly fully booked at the
    decision date and every extra room is really sold: it then equals `profit_physical()` with
    booked = capacity. See docs/business_assumptions.md.
    """
    k, actual, adr = (np.asarray(x, dtype=float) for x in (k, actual, adr))
    return adr * (r * np.minimum(k, actual) - w * np.maximum(k - actual, 0))


def profit_physical(
    k, actual, booked, cap, adr, r: float, w: float, sale_probability=1.0
) -> np.ndarray:
    """The reference for `profit()`: calculates with the real rooms, not only with k and actual.

    At the decision date `booked` rooms are sold and the hotel has `cap` rooms. The hotel sells k
    extra rooms, and `actual` rooms become free. A room that is sold on top of the capacity and
    becomes free yields r × adr; every guest above the capacity costs w × adr.

    With booked = cap this is exactly `profit()`. If the hotel is already above its capacity, or
    rooms stay empty, `profit()` differs. Only for the tests and the assumptions: the dataset does
    not say how many rooms were sold at the decision date.

    `sale_probability`: which share of the k advised rooms the hotel really sells (rounded down).
    1: every advised room finds a buyer, as `profit()` assumes.
    """
    k, actual, booked, cap, adr = (
        np.asarray(x, dtype=float) for x in (k, actual, booked, cap, adr)
    )
    k = np.floor(np.asarray(sale_probability, dtype=float) * k)
    needed = booked - actual + k
    walked = np.maximum(needed - cap, 0)
    # Extra sold rooms that find a place: k minus the walked guests, but no more than the rooms
    # that would stay empty without overbooking.
    empty_without = np.maximum(cap - (booked - actual), 0)
    filled = np.minimum(k, empty_without)
    return adr * (r * filled - w * walked)


def summary(group: pd.DataFrame, sensitivity: list) -> pd.Series:
    """One row of the assessment: error, risk and euros over the nights of `group`."""
    full = group[group["full"]]
    too_many = group["actual"] < group["k"]
    shortfall = np.maximum(group["k"] - group["actual"], 0)
    out = {
        "nights": len(group),
        "mae": (group["expected"] - group["actual"]).abs().mean(),
        "bias": (group["expected"] - group["actual"]).mean(),
        "predicted_actual": group["expected"].sum() / group["actual"].sum(),
        "too_many": (group["actual"] < group["k"]).mean(),
        "mean_k": group["k"].mean(),
        "zero_advice": (group["k"] == 0).mean(),
        # Three denominators for the risk: all nights (too_many), only the fully booked ones, only
        # the nights with overbooking (k > 0). And how many rooms too many.
        "too_many_full": too_many[group["full"]].mean() if group["full"].any() else np.nan,
        "nights_k_pos": int((group["k"] > 0).sum()),
        "too_many_k_pos": too_many[group["k"] > 0].mean() if (group["k"] > 0).any() else np.nan,
        "shortfall_mean": shortfall.mean(),
        "shortfall_p95": shortfall.quantile(0.95),
        "shortfall_max": shortfall.max(),
        "max_advice": ((group["k"] == group["maximum"]) & (group["maximum"] > 0)).mean(),
        "full_nights": len(full),
        "euro_per_full_night": full["euro"].mean(),
        "walked": full["walked"].mean(),
    }
    for variant in sensitivity:
        column = f"euro_r{variant['r']}_w{variant['w']}"
        out[column] = full[column].mean()
    return pd.Series(out)


def nights_with_euros(
    nights: pd.DataFrame, factor: dict, cap: dict, occupied: pd.DataFrame, cfg: dict, confidence
) -> pd.DataFrame:
    """Per hotel-night: advice k, fully booked or not, the euros (also for the other r and w from
    `amounts.sensitivity`) and the walked guests.
    """
    a, b = cfg["advice"], cfg["amounts"]
    n = with_advice(nights, factor, cap, cfg, confidence)
    n = n.merge(occupied, on=["hotel", "night"], how="left").fillna({"occupied": 0})
    n["full"] = n["occupied"] >= a["fully_booked_from"] * n["hotel"].map(cap)
    n["euro"] = profit(n["k"], n["actual"], n["adr"], b["r"], b["w"])
    for variant in b["sensitivity"]:
        n[f"euro_r{variant['r']}_w{variant['w']}"] = profit(
            n["k"], n["actual"], n["adr"], variant["r"], variant["w"]
        )
    n["walked"] = np.maximum(n["k"] - n["actual"], 0)
    return n


def assess(
    nights: pd.DataFrame,
    factor: dict[str, float],
    cap: dict[str, float],
    occupied: pd.DataFrame,
    cfg: dict,
    confidence: float | None = None,
    detail: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """The ML metric and the business metric, per hotel and for both together.

    With `detail=True` also the table per hotel-night, for the error analysis.

    mae                  mean |expected - actual| per hotel-night. The ML metric
    bias                 mean (expected - actual) per hotel-night. Negative: underestimates
    predicted_actual     sum expected / sum actual. 1 is well calibrated
    too_many             share of nights with fewer cancellations than k: the measured exceedance.
                         Nominally at most 1 - confidence. Also only over the fully booked
                         nights (too_many_full) and the nights with k > 0 (too_many_k_pos)
    shortfall_mean/p95/max  max(k - actual, 0): how many rooms too many, on average and in the tail
    zero_advice          share of nights with k = 0
    max_advice           share of nights on which k reaches the maximum per night
    euro_per_full_night  euro proxy per fully booked night, with r and w from the config
    walked               walked guests per fully booked night
    """
    n = nights_with_euros(nights, factor, cap, occupied, cfg, confidence)
    sensitivity = cfg["amounts"]["sensitivity"]
    per_hotel = {hotel: summary(group, sensitivity) for hotel, group in n.groupby("hotel")}
    per_hotel["both"] = summary(n, sensitivity)
    table = pd.DataFrame(per_hotel).T.rename_axis("hotel").reset_index()
    return (table, n) if detail else table
