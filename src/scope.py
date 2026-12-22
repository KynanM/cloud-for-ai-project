"""The scope: which bookings the model may assess. One source for training and prediction.

Training keeps only bookings within the scope of part 1 (`clean()` in src/data.py) that are active
at their decision date (`make_label()`). The same limits must hold at prediction time, otherwise
the hotel gets an advice for bookings the model was never trained on. The input schema
(`schema.INPUT_DATA`) lets those bookings through on purpose: it checks whether an export is valid,
not whether the model may say something about it.

Every excluded booking gets a reason (`REASONS`). The request as a whole has to meet the decision
contract (contract A, docs/inputcontract.md): the decision date `as_of` is `horizon_days` before
the advice night.
"""

import logging

import numpy as np
import pandas as pd

from .dates import arrival_date

logger = logging.getLogger(__name__)

# From the cleaning of part 1: hold for training and for prediction
CLEANING = ["non_refund", "adr_too_low", "adr_too_high", "zero_nights"]
# Only at prediction time: in training make_label() handles this through the decision date
CONTRACT = ["lead_time_below_horizon", "already_arrived"]
REASONS = CLEANING + CONTRACT


class OutOfScopeError(ValueError):
    """The request as a whole is outside the decision contract or the scope of the model.

    `reason` is a short code, the message explains what is wrong.
    """

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


def cleaning_mask(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per booking and per cleaning reason: True if the booking is out of scope because of it."""
    lines = cfg["cleaning"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    return pd.DataFrame(
        {
            "non_refund": df["deposit_type"] == lines["excluded_deposit"],
            "adr_too_low": df["adr"] <= lines["adr_min"],
            "adr_too_high": df["adr"] >= lines["adr_max"],
            "zero_nights": nights <= 0,
        },
        index=df.index,
    )


def contract_mask(
    df: pd.DataFrame, cfg: dict, night: pd.Timestamp, as_of: pd.Timestamp
) -> pd.DataFrame:
    """Per booking: is it outside contract A for the advice night?

    lead_time_below_horizon  booked less than horizon_days ahead: at its own decision date it did
                             not exist yet, the model never saw such bookings
    already_arrived          stays during the advice night but arrived before the decision date
                             (a stay of more than 30 nights): no longer an active booking at T

    "Booked after the decision date" is not a separate reason: for a booking that includes the
    night, arrival ≤ night, so booked = arrival − lead_time ≤ night − 30 = as_of as soon as
    lead_time ≥ 30. The first reason already covers that check (docs/inputcontract.md).
    """
    arrival = arrival_date(df)
    departure = arrival + pd.to_timedelta(
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"], unit="D"
    )
    in_night = (arrival <= night) & (night < departure)
    return pd.DataFrame(
        {
            "lead_time_below_horizon": df["lead_time"] < cfg["label"]["horizon_days"],
            "already_arrived": in_night & (arrival < as_of),
        },
        index=df.index,
    )


def within_cleaning(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """True for every booking that passes the cleaning; data.clean() uses this."""
    return ~cleaning_mask(df, cfg).any(axis=1)


def first_reason(mask: pd.DataFrame) -> pd.Series:
    """Per booking the first reason in the order of REASONS, or empty."""
    reasons = np.array(mask.columns)
    where = mask.to_numpy()
    first = np.where(where.any(axis=1), reasons[where.argmax(axis=1)], "")
    return pd.Series(first, index=mask.index)


def decision_date(cfg: dict, night: pd.Timestamp, as_of, assumed: bool) -> pd.Timestamp:
    """The decision date of the request, checked against contract A.

    Empty: `night − horizon_days`, with a warning. Fails with OutOfScopeError if it is not
    exactly `horizon_days` before the advice night.
    """
    horizon = cfg["label"]["horizon_days"]
    if as_of is None or assumed:
        as_of = night - pd.Timedelta(days=horizon) if as_of is None else as_of
        logger.warning("No decision date (as_of) given: assumed %s", f"{as_of:%Y-%m-%d}")
    as_of = pd.Timestamp(as_of)
    if (night - as_of).days != horizon:
        raise OutOfScopeError(
            f"Contract A: the decision date is {horizon} days before the advice night. For night"
            f" {night:%Y-%m-%d} that is {night - pd.Timedelta(days=horizon):%Y-%m-%d},"
            f" not {as_of:%Y-%m-%d}.",
            "as_of_not_contract_a",
        )
    return as_of


def apply_policy(
    df: pd.DataFrame, reason: pd.Series, cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on the reason: (within scope, excluded with row and reason).

    Policy (`inference.out_of_scope`): `exclude` returns the excluded bookings, `reject` makes
    the whole request fail as soon as one booking is out of scope.
    """
    outside = reason != ""
    excluded = pd.DataFrame(
        {"row": np.flatnonzero(outside.to_numpy()), "reason": reason[outside].to_numpy()}
    )
    within = df[~outside]
    if outside.any():
        counts = reason[outside].value_counts().to_dict()
        logger.warning("%d booking(s) out of scope: %s", int(outside.sum()), counts)
        if cfg.get("inference", {}).get("out_of_scope", "exclude") == "reject":
            raise OutOfScopeError(
                f"{int(outside.sum())} booking(s) are outside the scope of the model: {counts}",
                "out_of_scope",
            )
    return within, excluded


def check_portfolio(within: pd.DataFrame, night: pd.Timestamp) -> None:
    """Fails if nothing is left after the exclusions, or if nobody stays in the advice night."""
    if within.empty:
        raise OutOfScopeError(
            "No booking is within the scope of the model.",
            "everything_out_of_scope",
        )
    arrival = arrival_date(within)
    departure = arrival + pd.to_timedelta(
        within["stays_in_weekend_nights"] + within["stays_in_week_nights"], unit="D"
    )
    if not ((arrival <= night) & (night < departure)).any():
        raise OutOfScopeError(
            f"No booking stays in the night of {night:%Y-%m-%d}: there is no portfolio"
            " to give an advice for.",
            "no_portfolio",
        )


def check_scope(
    df: pd.DataFrame, cfg: dict, night, as_of=None, assumed: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the input into (within scope, excluded with reason). Fails with OutOfScopeError if
    the request as a whole is not valid.

    `as_of` empty: the decision date is then `night − horizon_days` (contract A), with a warning.
    The policy for bookings out of scope: see apply_policy().
    """
    if len(df) == 0:
        raise OutOfScopeError("No bookings in the request.", "empty")
    night = pd.Timestamp(night)
    as_of = decision_date(cfg, night, as_of, assumed)
    mask = pd.concat([cleaning_mask(df, cfg), contract_mask(df, cfg, night, as_of)], axis=1)
    within, excluded = apply_policy(df, first_reason(mask[REASONS]), cfg)
    check_portfolio(within, night)
    return within, excluded
