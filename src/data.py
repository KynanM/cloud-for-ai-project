"""Read the data and validate it right away. What is not valid does not get past this module."""

import logging
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from . import schema
from .dates import arrival_date
from .scope import within_cleaning

logger = logging.getLogger(__name__)


def load_data(
    path: str | Path, validate_with: pa.DataFrameSchema | None = schema.TRAINING
) -> pd.DataFrame:
    """Read a csv and validate it against a schema. Fails with InvalidDataError.

    `lazy=True` collects all errors at once, instead of stopping at the first one.
    Pass `validate_with=None` to read without validation. Only do that to see what goes wrong
    without it.
    """
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise InvalidDataError(f"{path} is empty: no columns, no bookings.", []) from None
    if validate_with is None:
        return df
    return validate(df, validate_with, path)


@contextmanager
def stop_on_error():
    """For the commands (main): invalid data stops with a readable message, without a stack trace.

    The library raises InvalidDataError; only the command line turns it into SystemExit
    (lesson 5 p. 45). Works as `with stop_on_error():` and as decorator `@stop_on_error()`.
    """
    try:
        yield
    except InvalidDataError as error:
        raise SystemExit(str(error)) from None


class InvalidDataError(ValueError):
    """The data does not match the schema. The message is the summary per check.

    `errors` per field: [{"column", "check", "rows", "examples"}], for an API response.
    """

    def __init__(self, message: str, errors: list[dict]):
        super().__init__(message)
        self.errors = errors


def validate(df: pd.DataFrame, against: pa.DataFrameSchema, source="input_data") -> pd.DataFrame:
    """Validate against a schema, all errors at once (`lazy=True`).

    Fails with InvalidDataError, with the summary per check as its message.
    """
    try:
        return against.validate(df, lazy=True)
    except pa.errors.SchemaErrors as errors:
        items = per_check(errors)
        # Log first, so the error is in the log file too.
        logger.error(
            "%s does not match the schema: %d errors in %d check(s)",
            source,
            len(errors.failure_cases),
            len(items),
        )
        raise InvalidDataError(summary(items, source), items) from None


def per_check(errors: pa.errors.SchemaErrors) -> list[dict]:
    """The errors per column and check, as plain values (no numpy types).

    Grouped once: the API returns this list, and summary() turns it into text.
    """
    out = []
    for (column, check), group in errors.failure_cases.groupby(["column", "check"], dropna=False):
        out.append(
            {
                "column": None if pd.isna(column) else str(column),
                "check": str(check),
                "rows": int(len(group)),
                "examples": [str(v) for v in group["failure_case"].unique()[:3]],
            }
        )
    return out


def summary(errors: list[dict], source) -> str:
    """One line per failed check, with three examples, instead of a wall of text."""
    lines = [f"{source} does not match the schema:"]
    for f in errors:
        column = f["column"] or "whole table"
        examples = ", ".join(f["examples"])
        lines.append(f"  {column}: {f['check']}, {f['rows']} rows wrong, e.g. {examples}")
    return "\n".join(lines)


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Remove the bookings outside the scope of part 1. See configs/default.yaml.

    The same rules as at prediction time: src/scope.py is the only place where they are defined.
    """
    return df[within_cleaning(df, cfg)]


def make_label(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep the bookings that are still active at the decision date, and add the label.

    Decision date T = arrival minus the horizon. Active at T: booked before T and not cancelled
    yet. Label 1: that booking still cancels afterwards or becomes a no-show.
    """
    arrival = arrival_date(df)
    booked = arrival - pd.to_timedelta(df["lead_time"], unit="D")
    decision_date = arrival - pd.Timedelta(days=cfg["label"]["horizon_days"])
    status_date = pd.to_datetime(df["reservation_status_date"], format="%Y-%m-%d")

    already_cancelled = (df["reservation_status"] == "Canceled") & (status_date <= decision_date)
    active = (booked <= decision_date) & ~already_cancelled

    out = df[active].copy()
    out[cfg["target"]] = (out["reservation_status"] != "Check-Out").astype(int)
    return out


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """From the raw export to the training set: clean, then derive the label."""
    return make_label(clean(df, cfg), cfg)
