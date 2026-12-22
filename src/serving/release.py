"""What src.train prepares for part 3 (serving and monitoring) after retraining.

- the software gate: latency of an advice job and size of the model (lesson 06 p. 23: the software
  metric is the constraint)
- the manifest, with the reference distributions and the drift thresholds that
  src.serving.monitoring uses per request (lesson 10)

src.train calls prepare_serving() and saves afterwards. It cannot be left out: the software gate
runs a real advice job (run_job), and the CI, the API and the monitoring rely on the manifest and
its drift thresholds.
"""

from __future__ import annotations

import tempfile
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd

from ..data import arrival_date
from ..gates import software_gates, to_dicts
from ..nights import per_night
from ..predict import run_job
from ..scope import check_scope
from .manifest import make_manifest
from .monitoring import drift_thresholds, reference

if TYPE_CHECKING:
    from ..train import Model


def portfolio_from_one_night(part: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
    """The bookings that stay in the night with the median portfolio of `part`, without the label.

    For the software gate: a realistic advice job, from the validation set (never the test set).
    """
    nights = per_night(part, np.zeros(len(part)), cfg)
    per_date = nights.groupby("night")["bookings"].sum().sort_values()
    night = pd.Timestamp(per_date.index[len(per_date) // 2])
    arrival = arrival_date(part)
    departure = arrival + pd.to_timedelta(
        part["stays_in_weekend_nights"] + part["stays_in_week_nights"], unit="D"
    )
    within = part[(arrival <= night) & (night < departure)]
    return within.drop(columns=[cfg["target"]]), night


def measure_software(model: Model, v: dict, cap: dict, parts: dict, cfg: dict) -> list:
    """The software gates: the model that will be saved, on one night of the validation set."""
    part, night = portfolio_from_one_night(parts["validation"], cfg)
    settings = {"factor": v["factor"], "capacity": cap}
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    # Report once what is out of scope; src.scope is quiet during the 33 runs (gates.quiet)
    check_scope(part, cfg, night, as_of=as_of)
    one_job = partial(run_job, part, model, settings, cfg, night, as_of=as_of)
    with tempfile.TemporaryDirectory() as tmp:
        temporary = Path(tmp) / "model.joblib"
        joblib.dump(model, temporary, compress=cfg["model"]["compress"])  # as saved
        return software_gates(one_job, temporary, cfg)


def compose_manifest(
    df: pd.DataFrame, raw: pd.DataFrame, parts: dict, items: list, g: dict, cfg: dict, gates: bool
) -> dict:
    """The manifest of the run: config, data, gates, and the reference for the drift check."""
    manifest = make_manifest(cfg, raw, g)
    manifest["gates_skipped"] = not gates
    manifest["gates"] = to_dicts(items)
    # Distributions of the retraining set, for the drift check per request
    manifest["reference"] = reference(parts["retraining"])
    # Alarm thresholds for the drift, tuned on validation portfolios (src/serving/monitoring.py)
    manifest["drift_thresholds"] = drift_thresholds(
        df,
        manifest["reference"],
        g["validation_start"],
        g["validation_end"],
    )
    return manifest


def prepare_serving(
    model: Model, df: pd.DataFrame, raw: pd.DataFrame, measured: dict, cfg: dict, approve
) -> tuple[dict, list]:
    """Software gate and manifest. `approve(items, gates)` is src.train.check_gates, so training
    checks and logs all gates in the same way.

    `measured`: the parts, limits (g), validation (v), capacity (cap), the gates so far (list) and
    whether the gates apply (gates). Returns the manifest and the full list of gates.
    """
    software = measure_software(model, measured["v"], measured["cap"], measured["parts"], cfg)
    approve(software, measured["gates"])
    items = measured["items"] + software
    manifest = compose_manifest(
        df, raw, measured["parts"], items, measured["g"], cfg, measured["gates"]
    )
    return manifest, items
