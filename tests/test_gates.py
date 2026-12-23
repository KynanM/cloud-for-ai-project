"""The release gates: ML, policy and software, each tested separately."""

import logging

import pandas as pd
import pytest

from src.gates import Gate, ml_gates, policy_gates, software_gates


def per_hotel(too_many_city=0.10, too_many_resort=0.15, calibration_city=1.0):
    return pd.DataFrame(
        {
            "hotel": ["City Hotel", "Resort Hotel", "both"],
            "too_many": [too_many_city, too_many_resort, 0.12],
            "predicted_actual": [calibration_city, 1.0, 1.0],
        }
    )


def test_policy_per_hotel_not_pooled(cfg):
    # Together 12 %, but City 22 %: the gate has to fail, as it would on the test
    gates = policy_gates(per_hotel(too_many_city=0.22), cfg)
    assert {p.name: p.passed for p in gates} == {
        "too many City Hotel": False,
        "too many Resort Hotel": True,
    }


def test_ml_gates(cfg):
    v = {"auc": 0.69, "mae": 4.7, "mae_rule_of_thumb": 6.4}
    assert all(p.passed for p in ml_gates(v, per_hotel(), cfg))
    bad = ml_gates(
        {"auc": 0.55, "mae": 7.0, "mae_rule_of_thumb": 6.4}, per_hotel(calibration_city=2.7), cfg
    )
    assert {p.name for p in bad if not p.passed} == {
        "AUC",
        "MAE per hotel-night",
        "predicted/actual City Hotel",
    }


@pytest.mark.slow
def test_software_gate_measures_the_latency(cfg, tmp_path):
    file = tmp_path / "model.joblib"
    file.write_bytes(b"x" * 1024)
    fast = software_gates(lambda: None, file, cfg, repetitions=5)
    assert all(p.passed for p in fast)

    import time

    slow = software_gates(lambda: time.sleep(1.2), file, cfg, repetitions=2)
    assert not slow[0].passed


def test_software_gate_does_not_repeat_the_scope_warning(cfg, tmp_path, caplog):
    # Arrange: a job that warns on every run, as src.scope does for a booking out of scope
    file = tmp_path / "model.joblib"
    file.write_bytes(b"x" * 1024)
    scope = logging.getLogger("src.scope")
    level_ervoor = scope.level

    # Act
    with caplog.at_level(logging.INFO):
        software_gates(lambda: scope.warning("1 booking(en) out of scope"), file, cfg, 5)

    # Assert: logged once at most, and the level of the logger is back to what it was
    assert sum("out of scope" in r.getMessage() for r in caplog.records) <= 1
    assert scope.level == level_ervoor


def test_text_says_whether_the_gate_failed():
    assert "FAILED" in Gate("AUC", "ml", 0.5, 0.6, "≥", False).text()
