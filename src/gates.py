"""The release gates: a model is only saved if it passes all of them.

Three kinds, all on the validation set (never on the test set):

- ML: the AUC at least `model.minimum_auc`, the MAE per hotel-night lower than that of the rule of
  thumb, and per hotel predicted/actual within `gates.calibration_per_hotel`
- policy: per hotel at most `advice.risk_limit` of the nights with fewer cancellations than k.
  Pooled is not enough: an average can hide one hotel (City 22% on the test set)
- software: the p95 latency of the core on a portfolio of one night within the limit from
  configs/benchmark.yaml (lesson 06 p. 23: the software metric is the constraint), and the model
  file not larger than `gates.max_model_mb`

Every gate is measured and logged, also when an earlier one already failed: the manifest and the
log then say why a model was not saved.
"""

import logging
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import PROJECT


@dataclass
class Gate:
    name: str
    kind: str  # ml | policy | software
    value: float
    limit: float | str
    direction: str  # "≥", "<", "≤", "within"
    passed: bool

    def text(self) -> str:
        """The gate in one line for the log, e.g. '[ok] ml: AUC = 0.6954 (≥ 0.6)'."""
        draw = "ok" if self.passed else "FAILED"
        limit = f"{self.direction} {self.limit}"
        return f"[{draw}] {self.kind}: {self.name} = {self.value:.4g} ({limit})"


def to_dicts(gates: list[Gate]) -> list[dict]:
    """The gates as dicts, for the manifest."""
    return [asdict(p) for p in gates]


def ml_gates(v: dict, per_hotel: pd.DataFrame, cfg: dict) -> list[Gate]:
    """AUC, MAE against the rule of thumb and predicted/actual per hotel, on the validation set."""
    minimum = cfg["model"]["minimum_auc"]
    low, high = cfg["gates"]["calibration_per_hotel"]
    out = [
        Gate("AUC", "ml", v["auc"], minimum, "≥", v["auc"] >= minimum),
        Gate(
            "MAE per hotel-night",
            "ml",
            v["mae"],
            round(v["mae_rule_of_thumb"], 4),
            "< rule of thumb",
            v["mae"] < v["mae_rule_of_thumb"],
        ),
    ]
    for _, row in per_hotel[per_hotel["hotel"] != "both"].iterrows():
        w = float(row["predicted_actual"])
        out.append(
            Gate(
                f"predicted/actual {row['hotel']}",
                "ml",
                w,
                f"[{low}, {high}]",
                "within",
                low <= w <= high,
            )
        )
    return out


def policy_gates(per_hotel: pd.DataFrame, cfg: dict) -> list[Gate]:
    """Per hotel at most `advice.risk_limit` of the nights with too many rooms."""
    limit = cfg["advice"]["risk_limit"]
    return [
        Gate(
            f"too many {row['hotel']}",
            "policy",
            float(row["too_many"]),
            limit,
            "≤",
            row["too_many"] <= limit,
        )
        for _, row in per_hotel[per_hotel["hotel"] != "both"].iterrows()
    ]


def slo_p95_ms() -> float:
    """The limit for the p95 latency from configs/benchmark.yaml (normal workload)."""
    bench = yaml.safe_load((PROJECT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
    return float(bench["slo"]["normal"]["p95_latency_ms"])


@contextmanager
def quiet(name: str, level: int = logging.ERROR):
    """During a measurement: no repeated warnings from `name`, errors still come through.

    Running the same job 33 times gives the same WARNING 33 times, which hides a real one. The
    workload stays the same: only what is logged changes.
    """
    logger = logging.getLogger(name)
    previous = logger.level
    logger.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(previous)


def software_gates(measure_job, model_path: Path, cfg: dict, repetitions: int = 30) -> list[Gate]:
    """`measure_job()` runs one advice job on a portfolio of one night.

    What the job reports about the scope is reported once by the caller, before the measurement
    (src/serving/release.py).
    """
    times = []
    with quiet("src.scope"):
        for _ in range(3):
            measure_job()
        for _ in range(repetitions):
            start = time.perf_counter()
            measure_job()
            times.append((time.perf_counter() - start) * 1000)
    p95 = float(np.percentile(times, 95))
    limit = slo_p95_ms()
    mb = Path(model_path).stat().st_size / 2**20
    max_mb = cfg["gates"]["max_model_mb"]
    return [
        Gate("p95 latency core, one night (ms)", "software", p95, limit, "≤", p95 <= limit),
        Gate("model file (MB)", "software", mb, max_mb, "≤", mb <= max_mb),
    ]
