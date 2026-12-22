"""Load a saved model and predict for bookings that are active at the decision date.

python -m src.predict data/new_bookings.csv
python -m src.predict data/new_bookings.csv --night 2017-08-16
python -m src.predict data/new_bookings.csv --without-schema  # only for diagnosis
python -m src.predict data/new_bookings.csv --output advice.csv --metrics-json metrics.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import schema
from .config import PROJECT, load_config
from .data import InvalidDataError, arrival_date, load_data, stop_on_error, validate
from .features import to_text
from .logbook import set_up_logging
from .nights import per_night, with_advice
from .probabilities import (
    predict_probabilities,  # also available as src.predict.predict_probabilities
)
from .scope import OutOfScopeError, check_scope
from .serving.manifest import check
from .serving.timing import Timing

# `Model` is only a type hint (Pipeline or RuleOfThumb). Prediction does not need the
# training code: this way the API does not import src/train.py.
if TYPE_CHECKING:
    from .train import Model

# With `python -m` this module is called "__main__". __spec__.name keeps the real name, so the
# log lines always say which module they come from.
logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)


def load_model(path: str | Path) -> Model:
    """The model that src.train saved; it refers to src.features, so that module has to stay."""
    return joblib.load(path)


def unknown_categories(model: Model, df: pd.DataFrame, cfg: dict) -> dict[str, list[str]]:
    """Per column the values the model never saw during training.

    For an unknown group the rule of thumb itself falls back on the hotel: nothing to report.
    """
    if not isinstance(model, Pipeline):
        return {}
    encoder = model.named_steps["preprocessing"].named_transformers_["cat"]["encoder"]
    columns = cfg["features"]["categorical"]
    text = to_text(df[columns])
    unknown = {
        column: sorted(set(text[column]) - set(known))
        for column, known in zip(columns, encoder.categories_, strict=True)
    }
    return {column: values for column, values in unknown.items() if values}


def load_advice(path: str | Path) -> dict:
    """The spread factor and the capacity per hotel, saved by src.train."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def advise_from_probabilities(
    probabilities: np.ndarray, settings: dict, df: pd.DataFrame, cfg: dict, night=None
) -> pd.DataFrame:
    """From probabilities per booking to the advice k per hotel-night. Does not predict again."""
    nights = per_night(df, probabilities, cfg, begin=night, end=night)
    return with_advice(nights, settings["factor"], settings["capacity"], cfg)


def advise(model: Model, settings: dict, df: pd.DataFrame, cfg: dict, night=None) -> pd.DataFrame:
    """From bookings to the advice k per hotel-night: how many extra rooms the hotel may sell.

    One row per hotel-night, with the number of bookings, the expected number of cancellations,
    the maximum per night and k. With `night` only that night.

    For tests and the E1 measurement; the command line and the API use run_job().
    """
    return advise_from_probabilities(
        predict_probabilities(model, df, cfg), settings, df, cfg, night
    )


@dataclass
class Job:
    """What an advice job returns."""

    advice: pd.DataFrame  # one row per hotel for the advice night, validated (schema.ADVICE)
    probabilities: np.ndarray  # one per booking within scope
    excluded: pd.DataFrame  # row (position in the input) and reason
    as_of: pd.Timestamp  # the decision date (contract A)


def default_night(df: pd.DataFrame) -> pd.Timestamp:
    """The first arrival in the file. An impossible date is an error in the input."""
    try:
        return arrival_date(df).min()
    except ValueError as error:
        raise InvalidDataError(
            f"The arrival date does not exist in at least one row ({error}).",
            [{"column": "arrival_date_*", "check": "date exists", "rows": None}],
        ) from None


def job_metadata(df: pd.DataFrame, table: pd.DataFrame, excluded: pd.DataFrame, as_of) -> dict:
    """The size of an advice job, for the measurement: bookings, booking-nights, excluded."""
    return {
        "n_bookings": int(len(df)),
        "n_booking_nights": int((df["stays_in_weekend_nights"] + df["stays_in_week_nights"]).sum()),
        "n_hotels": int(df["hotel"].nunique()),
        "n_output_nights": int(len(table)),
        "n_excluded": int(len(excluded)),
        "excluded_per_reason": excluded["reason"].value_counts().to_dict(),
        "as_of": f"{pd.Timestamp(as_of):%Y-%m-%d}",
    }


def run_job(
    df: pd.DataFrame,
    model: Model,
    settings: dict,
    cfg: dict,
    night,
    timing: Timing | None = None,
    validate_input: bool = True,
    as_of=None,
) -> Job:
    """The core of an advice job, shared by the command line and the API.

    Validate the input (shape), check scope and decision contract (src/scope.py), predict once,
    sum per hotel-night, compute the advice k, and validate the advice. Every step is a phase in
    `timing`, to show where the time goes (docs/softwaremetric.md). Fails with InvalidDataError if
    the input or the advice is not valid, and with OutOfScopeError if the request is outside the
    contract (docs/inputcontract.md).
    """
    timing = Timing() if timing is None else timing
    night = pd.Timestamp(night)
    if validate_input:
        with timing.phase("schema"):
            df = validate(df, schema.input_schema(cfg))
    with timing.phase("scope"):
        assumed = as_of is None
        if assumed:
            as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
        df, excluded = check_scope(df, cfg, night, as_of, assumed=assumed)
    with timing.phase("predict"):
        probabilities = predict_probabilities(model, df, cfg)
    with timing.phase("aggregate"):
        # One night: per_night() then does not expand every stay (E9, e9_aggregation.csv)
        nights = per_night(df, probabilities, cfg, begin=night, end=night)
    with timing.phase("advice"):
        table = with_advice(nights, settings["factor"], settings["capacity"], cfg)
    with timing.phase("validate_advice"):
        validate(table, schema.ADVICE, "advice")
    timing.extra.update(job_metadata(df, table, excluded, as_of))
    return Job(table, probabilities, excluded, pd.Timestamp(as_of))


def read_arguments(argv: list[str]) -> argparse.Namespace:
    """The options of python -m src.predict (see docs/usage.md)."""
    parser = argparse.ArgumentParser(description="Predict cancellations and give the advice k.")
    parser.add_argument("path", help="csv with the bookings that are active at the decision date")
    parser.add_argument("--without-schema", action="store_true", help="only for diagnosis")
    parser.add_argument("--config", default=PROJECT / "configs" / "default.yaml")
    parser.add_argument(
        "--night",
        help="YYYY-MM-DD. Default: the first arrival in the file. Contract A: you decide"
        " 30 days before the arrival of the bookings that arrive on this night",
    )
    parser.add_argument(
        "--as-of",
        help="YYYY-MM-DD, the decision date: night − 30 days (contract A). Empty: assumed",
    )
    parser.add_argument("--output", help="csv for the advice per hotel-night")
    parser.add_argument("--metrics-json", help="json with the time per phase and peak memory")
    return parser.parse_args(argv)


def run_cli_job(
    args, df, model, settings: dict, cfg: dict, timing: Timing
) -> tuple[Job, pd.Timestamp]:
    """Schema, warnings for unknown categories, and the job. An error in the input or the scope
    stops with a readable message (ERROR in the log), without a stack trace.
    """
    try:
        # The schema first: a missing column or a month that does not exist then gives the clear
        # message per check, not an error from a later step.
        if not args.without_schema:
            with timing.phase("schema"):
                df = validate(df, schema.input_schema(cfg), args.path)
        with timing.phase("unknown_categories"):
            unknown = unknown_categories(model, df, cfg)
        for column, values in unknown.items():
            logger.warning(
                "The model was not trained on %s = %s; predictions for it are less reliable.",
                column,
                ", ".join(values),
            )
        night = pd.Timestamp(args.night) if args.night else default_night(df)
        job = run_job(
            df, model, settings, cfg, night, timing, validate_input=False, as_of=args.as_of
        )
    except (InvalidDataError, OutOfScopeError) as error:
        logger.error("%s", error)
        raise SystemExit(str(error)) from None
    return job, night


def report(job: Job, night: pd.Timestamp, cfg: dict) -> None:
    """The advice per hotel in the log, in the words of the revenue manager."""
    table, probabilities = job.advice, job.probabilities
    logger.info(
        "%d bookings. Mean probability of cancelling: %.1f%%",
        len(probabilities),
        100 * probabilities.mean(),
    )
    logger.info("Expected number of cancellations: %.1f", probabilities.sum())
    logger.info(
        "Advice for the night of %s (confidence %.0f%%):",
        f"{night:%d-%m-%Y}",
        100 * cfg["advice"]["confidence"],
    )
    with_maximum = cfg["advice"]["max_share"] is not None
    for _, row in table.iterrows():
        logger.info(
            "  %-13s%4d bookings, %.1f cancellations expected: overbook %d room(s)%s",
            row["hotel"],
            row["bookings"],
            row["expected"],
            row["k"],
            f" (maximum {row['maximum']})" if with_maximum else "",
        )


def write_output(args, job: Job, manifest: dict, night: pd.Timestamp, timing: Timing) -> None:
    """The advice (and the excluded bookings) to --output, the measurements to --metrics-json."""
    if args.output:
        with timing.phase("write"):
            job.advice.to_csv(args.output, index=False)
            if not job.excluded.empty:
                job.excluded.to_csv(f"{args.output}.excluded.csv", index=False)
    if args.metrics_json:
        timing.extra.update(
            {
                "run_id": manifest["run_id"],
                "commit": manifest["commit"],
                "night": f"{night:%Y-%m-%d}",
            }
        )
        timing.write(args.metrics_json)


@stop_on_error()
def main(argv: list[str]) -> None:
    """python -m src.predict: from a CSV with bookings to the advice k, with clear errors."""
    timing = Timing()
    args = read_arguments(argv)
    with timing.phase("config"):
        cfg = load_config(args.config)
        set_up_logging(cfg, "predict")
    # load_config silently replaces the model paths if the variable is set; this makes it visible
    if os.environ.get("OVERBOOKING_MODEL_DIR"):
        logger.info("Model from OVERBOOKING_MODEL_DIR: %s", cfg["model"]["path"].parent)
    with timing.phase("read"):
        df = load_data(args.path, validate_with=None)
    with timing.phase("manifest"):
        manifest = check(cfg)
    logger.info("Run %s, commit %s", manifest["run_id"], manifest["commit"])
    with timing.phase("load_model_phase"):
        model = load_model(cfg["model"]["path"])
        settings = load_advice(cfg["model"]["advice_path"])
    job, night = run_cli_job(args, df, model, settings, cfg, timing)
    report(job, night, cfg)
    write_output(args, job, manifest, night, timing)


if __name__ == "__main__":
    main(sys.argv[1:])
