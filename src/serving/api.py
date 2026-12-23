"""The model behind an endpoint (part 3). Batch: one request with all bookings of a night.

uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
docker run -p 8000:8000 overbooking

POST /advice         all active bookings of one advice night → advice k per hotel
POST /probabilities  probability per booking (without advice), to use the probabilities yourself
GET  /health         does the service run, and with which model (run_id, commit)
GET  /               redirects to /docs, so the bare URL shows something you can try
GET  /docs           the documentation FastAPI makes from the type annotations (lesson 07 p. 13)

Input validation in two layers: Pydantic per field (type, range, allowed values: the same rules as
schema.INPUT_DATA, tested in tests/test_api.py), then Pandera and the scope check in run_job(). An
invalid request gets a 422 that says per field what is wrong; an unexpected error gives a 500 with
only the run id. The stack trace is in the log, never in a response.

Inference mode: batch, a whole night per request (docs/defense.md). The scheduled run is in
.github/workflows/nightly.yml; this endpoint does the same calculation on request. The model is
loaded once at startup; if it does not load, or model, advice and config do not belong together
(manifest), the service does not start.
Inference mode: batch, a whole night per request (docs/defense.md). No schedule runs: this endpoint
calculates on request. The model is loaded once at startup; if it does not load, or model, advice
and config do not belong together (manifest), the service does not start.
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import schema
from ..config import PROJECT, load_config
from ..data import InvalidDataError, validate
from ..logbook import set_up_logging
from ..predict import load_advice, load_model, predict_probabilities, run_job, unknown_categories
from ..scope import OutOfScopeError
from .manifest import check
from .monitoring import drift
from .timing import Timing

logger = logging.getLogger(__name__)

# The same allowed values as the schema (src/schema.py), not typed again. Literal turns them into
# a list of choices in /docs, and into a 422 that names the allowed values.
Month = Literal[tuple(schema.MONTHS)]  # type: ignore[valid-type]
Hotel = Literal[tuple(schema.HOTELS)]  # type: ignore[valid-type]
Meal = Literal[tuple(schema.MEALS)]  # type: ignore[valid-type]
Segment = Literal[tuple(schema.SEGMENTS)]  # type: ignore[valid-type]
Channel = Literal[tuple(schema.CHANNELS)]  # type: ignore[valid-type]
RoomType = Literal[tuple(schema.ROOM_TYPES)]  # type: ignore[valid-type]
Deposit = Literal[tuple(schema.DEPOSITS)]  # type: ignore[valid-type]
CustomerType = Literal[tuple(schema.CUSTOMER_TYPES)]  # type: ignore[valid-type]


class Booking(BaseModel):
    """One booking as the booking system exports it, at the decision date."""

    model_config = ConfigDict(extra="ignore")

    hotel: Hotel
    lead_time: int = Field(ge=0, le=3 * 365, description="days between booking and arrival")
    arrival_date_year: int = Field(ge=2015)
    arrival_date_month: Month
    arrival_date_day_of_month: int = Field(ge=1, le=31)
    stays_in_weekend_nights: int = Field(ge=0, le=schema.MAX_STAY)
    stays_in_week_nights: int = Field(ge=0, le=schema.MAX_STAY)
    adults: int = Field(ge=0)
    children: float | None = Field(default=None, ge=0)
    babies: int = Field(ge=0)
    meal: Meal
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2,3}$")
    market_segment: Segment
    distribution_channel: Channel
    is_repeated_guest: Literal[0, 1]
    previous_cancellations: int = Field(ge=0)
    previous_bookings_not_canceled: int = Field(ge=0)
    reserved_room_type: RoomType
    deposit_type: Deposit
    customer_type: CustomerType
    agent: float | None = Field(default=None, ge=0, description="id of the agent, empty: none")
    adr: float = Field(lt=10_000, description="price per night in euro")


# The request that /docs fills in: three made-up bookings, two of guests who cancelled before.
EXAMPLE_BOOKING = {
    "hotel": "City Hotel",
    "lead_time": 90,
    "arrival_date_year": 2017,
    "arrival_date_month": "August",
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 0,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "deposit_type": "No Deposit",
    "customer_type": "Transient",
    "agent": 9,
    "adr": 120,
}
CANCELLED_BEFORE = {**EXAMPLE_BOOKING, "previous_cancellations": 1}
EXAMPLE_BOOKINGS = [EXAMPLE_BOOKING, CANCELLED_BEFORE, CANCELLED_BEFORE]
EXAMPLE_ADVICE = {"night": "2017-08-15", "as_of": "2017-07-16", "bookings": EXAMPLE_BOOKINGS}


class AdviceRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_ADVICE})

    # The same first year as arrival_date_year. The last year is far enough for any real request
    # and keeps the date arithmetic away from the last date Python knows.
    night: date = Field(ge=date(2015, 1, 1), le=date(2100, 12, 31), description="the advice night")
    as_of: date | None = Field(
        default=None, description="the decision date: night − 30 days (contract A)"
    )
    bookings: list[Booking] = Field(min_length=1)


class ProbabilitiesRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"bookings": EXAMPLE_BOOKINGS}})

    bookings: list[Booking] = Field(min_length=1)


class State:
    """What is loaded at startup."""

    cfg: dict
    model: object
    settings: dict
    manifest: dict


state = State()


def load(config_path=None) -> None:
    """Load config, manifest, model and advice, from the paths in the config."""
    path = config_path or os.environ.get("OVERBOOKING_CONFIG", PROJECT / "configs" / "default.yaml")
    cfg = load_config(path)
    set_up_logging(cfg, "api")
    manifest = check(cfg)
    if manifest.get("gates_skipped"):
        raise SystemExit("This model skipped the gates: do not publish it.")
    state.cfg = cfg
    state.manifest = manifest
    state.model = load_model(cfg["model"]["path"])
    state.settings = load_advice(cfg["model"]["advice_path"])
    logger.info("API ready: run %s, model %s", manifest["run_id"], manifest["model"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, advice and manifest once, at the startup of the API."""
    load()
    yield


app = FastAPI(
    title="Overbooking per hotel-night",
    description="Advice k: how many extra rooms the hotel may sell. The model advises, the"
    " revenue manager decides.",
    version="3.0",
    lifespan=lifespan,
)


def commit() -> str:
    """The version of the code. Render sets RENDER_GIT_COMMIT; its build has no .git."""
    return os.environ.get("RENDER_GIT_COMMIT", state.manifest["commit"])


def log_request(path: str, status: int, latency_ms: float, **fields) -> None:
    """One structured line per request: the service metrics for src.serving.monitoring."""
    logger.info(
        "request %s %d %.1f ms",
        path,
        status,
        latency_ms,
        extra={
            "fields": {
                "kind": "request",
                "path": path,
                "status": status,
                "latency_ms": round(latency_ms, 2),
                "run_id": getattr(state, "manifest", {}).get("run_id"),
                **fields,
            }
        },
    )


def log_predictions(
    request_id: str, df: pd.DataFrame, predicted: np.ndarray, latency_ms: float, **fields
) -> None:
    """One line per booking: the full input, the probability, the latency and the model version.

    Per booking and not per request: a request holds hundreds of bookings, too much for one line.
    `latency_ms` is that of the whole request; `request_id` ties the lines to the request line.
    """
    for booking, probability in zip(df.to_dict(orient="records"), predicted, strict=True):
        logger.info(
            "prediction %.3f",
            probability,
            extra={
                "fields": {
                    "kind": "prediction",
                    "request_id": request_id,
                    "run_id": state.manifest["run_id"],
                    "commit": commit(),
                    "latency_ms": round(latency_ms, 2),
                    "probability": round(float(probability), 6),
                    "input": {k: None if pd.isna(v) else v for k, v in booking.items()},
                    **fields,
                }
            },
        )


def unknown_share(df: pd.DataFrame) -> float:
    """Share of bookings with at least one category the model never saw."""
    unknown = unknown_categories(state.model, df, state.cfg)
    if not unknown:
        return 0.0
    mask = np.zeros(len(df), dtype=bool)
    for column, values in unknown.items():
        mask |= df[column].astype(str).isin(values).to_numpy()
    return float(mask.mean())


def to_df(bookings: list[Booking]) -> pd.DataFrame:
    """The bookings from the request as a DataFrame, with the types of the export."""
    df = pd.DataFrame([b.model_dump() for b in bookings])
    df["country"] = df["country"].astype("str").where(df["country"].notna(), None)
    return df.astype({"children": float, "agent": float, "adr": float})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    """422 that says per field what is wrong, if the request does not have the right shape."""
    fields = [
        {"field": ".".join(str(d) for d in f["loc"] if d != "body"), "message": f["msg"]}
        for f in error.errors()
    ]
    log_request(request.url.path, 422, 0.0, error="invalid input", field_errors=fields[:5])
    return JSONResponse(status_code=422, content={"error": "invalid input", "fields": fields})


@app.exception_handler(InvalidDataError)
async def invalid_data(request: Request, error: InvalidDataError):
    """422 with the schema errors, if the bookings do not pass the schema."""
    log_request(request.url.path, 422, 0.0, error="schema", field_errors=error.errors[:5])
    return JSONResponse(
        status_code=422,
        content={"error": "input does not match the schema", "fields": error.errors},
    )


@app.exception_handler(OutOfScopeError)
async def out_of_scope(request: Request, error: OutOfScopeError):
    """422 with the reason, if the request is outside the contract."""
    log_request(request.url.path, 422, 0.0, error="out of scope", reason=error.reason)
    return JSONResponse(
        status_code=422,
        content={"error": "out of scope", "reason": error.reason, "message": str(error)},
    )


@app.exception_handler(Exception)
async def unexpected(request: Request, error: Exception):
    """500 without a stack trace in the response; the error is in the log."""
    logger.exception("500 on %s", request.url.path)
    log_request(request.url.path, 500, 0.0, error=type(error).__name__)
    return JSONResponse(
        status_code=500,
        content={"error": "internal error", "run_id": state.manifest.get("run_id")},
    )


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """The bare URL goes to the interactive documentation."""
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    """Which version runs: commit, training run, model and required certainty."""
    m = state.manifest
    return {
        "status": "ok",
        "run_id": m["run_id"],
        "commit": commit(),
        "model": m["model"],
        "confidence": state.cfg["advice"]["confidence"],
    }


@app.post("/advice")
def advice(request: AdviceRequest) -> dict:
    """All active bookings of one advice night, both hotels → advice k per hotel."""
    start = time.perf_counter()
    timing = Timing()
    with timing.phase("json_to_table"):
        df = to_df(request.bookings)
    job = run_job(
        df,
        state.model,
        state.settings,
        state.cfg,
        pd.Timestamp(request.night),
        timing,
        as_of=None if request.as_of is None else pd.Timestamp(request.as_of),
    )
    advice_ = [
        {
            "hotel": r.hotel,
            "bookings": int(r.bookings),
            "expected": round(float(r.expected), 3),
            "k": int(r.k),
        }
        for r in job.advice.itertuples()
    ]
    latency = (time.perf_counter() - start) * 1000
    result = timing.to_dict()
    request_id = uuid.uuid4().hex
    log_predictions(
        request_id,
        df.drop(index=df.index[job.excluded["row"]]),
        job.probabilities,
        latency,
        night=request.night.isoformat(),
    )
    log_request(
        "/advice",
        200,
        latency,
        request_id=request_id,
        night=request.night.isoformat(),
        n_bookings=len(df),
        n_excluded=len(job.excluded),
        excluded_per_reason=result.get("excluded_per_reason", {}),
        unknown_share=round(unknown_share(df), 4),
        drift_psi=drift(df, state.manifest.get("reference", {})),
        k={a["hotel"]: a["k"] for a in advice_},
        expected={a["hotel"]: a["expected"] for a in advice_},
    )
    return {
        "run_id": state.manifest["run_id"],
        "night": request.night.isoformat(),
        "as_of": job.as_of.date().isoformat(),
        "confidence": state.cfg["advice"]["confidence"],
        "advice": advice_,
        "excluded": job.excluded.to_dict(orient="records"),
        "latency_ms": round(latency, 2),
        "phases_ms": result["phases_ms"],
    }


@app.post("/probabilities")
def probabilities(request: ProbabilitiesRequest) -> dict:
    """The probability per booking that it still cancels or becomes a no-show. No advice, no scope
    check: you only get the raw probability.
    """
    start = time.perf_counter()
    df = validate(to_df(request.bookings), schema.input_schema(state.cfg))
    p = predict_probabilities(state.model, df, state.cfg)
    latency = (time.perf_counter() - start) * 1000
    request_id = uuid.uuid4().hex
    log_predictions(request_id, df, p, latency)
    log_request("/probabilities", 200, latency, request_id=request_id, n_bookings=len(df))
    return {"run_id": state.manifest["run_id"], "probabilities": [round(float(x), 6) for x in p]}
