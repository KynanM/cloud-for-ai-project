"""De releasepoorten (taak 2.5): ML, beleid en software, elk afzonderlijk getest."""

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


def test_beleid_per_hotel_niet_gepoold(cfg):
    # Gepoold 12 %, maar City 22 %: de poort moet falen, zoals op de test
    gates = policy_gates(per_hotel(too_many_city=0.22), cfg)
    assert {p.name: p.passed for p in gates} == {
        "too many City Hotel": False,
        "too many Resort Hotel": True,
    }


def test_ml_poorten(cfg):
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
def test_softwarepoort_meet_de_latency(cfg, tmp_path):
    file = tmp_path / "model.joblib"
    file.write_bytes(b"x" * 1024)
    fast = software_gates(lambda: None, file, cfg, repetitions=5)
    assert all(p.passed for p in fast)

    import time

    slow = software_gates(lambda: time.sleep(1.2), file, cfg, repetitions=2)
    assert not slow[0].passed


def test_softwarepoort_herhaalt_de_scopewaarschuwing_niet(cfg, tmp_path, caplog):
    # Arrange: een job die bij elke run waarschuwt, zoals src.scope bij een boeking buiten scope
    file = tmp_path / "model.joblib"
    file.write_bytes(b"x" * 1024)
    scope = logging.getLogger("src.scope")
    level_ervoor = scope.level

    # Act
    with caplog.at_level(logging.INFO):
        software_gates(lambda: scope.warning("1 booking(en) out of scope"), file, cfg, 5)

    # Assert: hoogstens één keer gelogd, en het niveau van de logger is terug zoals ervoor
    assert sum("out of scope" in r.getMessage() for r in caplog.records) <= 1
    assert scope.level == level_ervoor


def test_tekst_zegt_of_de_poort_faalde():
    assert "FAILED" in Gate("AUC", "ml", 0.5, 0.6, "≥", False).text()
