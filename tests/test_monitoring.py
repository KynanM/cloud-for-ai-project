"""Monitoring (taak 5.7): drift die het schema niet ziet, en het risico na de nacht."""

import json
import logging
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from src.serving.monitoring import (
    check,
    drift,
    main,
    psi,
    read_jsonlog,
    reference,
    report,
    risk_after_the_night,
)

# Deel 3: drift en alarmen; één test start de API. Alleen deel 2: pytest -m "not part3"
pytestmark = pytest.mark.part3
pytest.importorskip("httpx")  # staat alleen in de dev-lock


@pytest.fixture(scope="module")
def ref(df):
    return reference(df)


def test_psi_is_nul_bij_dezelfde_verdeling():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0, abs=1e-9)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.2


def test_dezelfde_data_geeft_geen_drift(df, ref):
    sample = df.sample(2000, random_state=1)
    assert max(drift(sample, ref).values()) < 0.1


def test_adr_per_verblijf_in_plaats_van_per_nacht_is_drift(df, ref):
    # De fout die het schema niet vangt: adr × aantal nachten blijft onder 10 000 per rij
    sample = df.sample(2000, random_state=1).copy()
    nights = sample["stays_in_weekend_nights"] + sample["stays_in_week_nights"]
    sample["adr"] = sample["adr"] * nights
    assert drift(sample, ref)["adr"] > 0.2


def test_een_verdwenen_segment_is_drift(df, ref):
    sample = df[df["market_segment"] != "Online TA"].sample(1000, random_state=1)
    assert drift(sample, ref)["market_segment"] > 0.2


def test_risico_na_de_nacht(cfg):
    nights = pd.DataFrame(
        {
            "hotel": ["City Hotel"] * 4,
            "night": pd.date_range("2017-07-01", periods=4),
            "k": [3, 3, 3, 3],
            "expected": [5.0, 5.0, 5.0, 5.0],
            "actual": [1, 5, 2, 6],
        }
    )
    table = risk_after_the_night(nights, cfg)
    assert table.loc[0, "too_many"] == pytest.approx(0.5)
    assert bool(table.loc[0, "alert"])


def test_controleer_maakt_alerts_uit_de_logs(cfg, tmp_path):
    nu = datetime.now(UTC).isoformat()
    basis = {"time": nu, "kind": "request", "status": 200}
    lines = [
        {**basis, "latency_ms": 50, "unknown_share": 0.0, "drift_psi": {"adr": 0.01}},
        {**basis, "latency_ms": 60, "unknown_share": 0.2, "drift_psi": {"adr": 9.0}},
        {**basis, "status": 500, "latency_ms": 0},
    ]
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "api.log").write_text("\n".join(json.dumps(r) for r in lines), encoding="utf-8")
    alerts = check({**cfg, "logs": log_dir}, out_dir=tmp_path / "output")
    kinds = {a["alert"] for a in alerts}
    assert {"5xx-errors", "many unknown categories", "drift in adr"} <= kinds
    assert (tmp_path / "output" / "alerts.jsonl").exists()


class Opvanger(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def api_log(cfg):
    """Send a request to the API and return the fields of every line it logs."""
    if not cfg["model"]["manifest_path"].exists():
        pytest.skip("geen getraind model in models/")
    from fastapi.testclient import TestClient

    from src import schema
    from src.data import load_data
    from src.serving.api import app

    df = load_data(cfg["data"]["example"], validate_with=None)
    bookings = json.loads(df[list(schema.INPUT_DATA.columns)].to_json(orient="records"))
    bookings[0]["deposit_type"] = "Non Refund"  # out of scope: gets no prediction

    def send(path, **body):
        handler = Opvanger()
        with TestClient(app) as client:
            # After the startup, because set_up_logging replaces the handlers
            logging.getLogger("src.serving.api").addHandler(handler)
            try:
                response = client.post(path, json={"bookings": bookings, **body})
            finally:
                logging.getLogger("src.serving.api").removeHandler(handler)
        assert response.status_code == 200, response.text
        return (
            bookings,
            response.json(),
            [r.fields for r in handler.records if hasattr(r, "fields")],
        )

    return send


def test_every_prediction_is_logged_with_its_input(api_log):
    bookings, _, lines = api_log("/advice", night="2017-08-15")
    predictions = [f for f in lines if f["kind"] == "prediction"]
    request = next(f for f in lines if f["kind"] == "request")

    # One line per booking within scope, with exactly the input of that booking
    assert [p["input"] for p in predictions] == bookings[1:]
    for p in predictions:
        assert 0 <= p["probability"] <= 1
        assert p["latency_ms"] > 0 and p["run_id"] and p["commit"]
        assert p["request_id"] == request["request_id"]
    # The line can be written as JSON, as in the log file on Render
    json.dumps(predictions, allow_nan=False)


def test_probabilities_are_logged_too(api_log):
    bookings, answer, lines = api_log("/probabilities")
    predictions = [f for f in lines if f["kind"] == "prediction"]
    assert [p["input"] for p in predictions] == bookings
    assert [p["probability"] for p in predictions] == answer["probabilities"]


def test_de_api_logt_elk_verzoek_met_drift(api_log):
    _, _, lines = api_log("/advice", night="2017-08-15")
    fields = next(f for f in lines if f["kind"] == "request")
    assert fields["status"] == 200
    assert {"latency_ms", "n_bookings", "unknown_share", "drift_psi"} <= set(fields)
    assert np.isfinite(fields["latency_ms"])


def test_drempels_geijkt_op_de_validatie_vangen_adr_per_verblijf(df, cfg, ref):
    from src.serving.monitoring import drift_thresholds, portfolios
    from src.train import limits

    g = limits(cfg)
    thresholds = drift_thresholds(df, ref, g["validation_start"], g["validation_end"])
    assert all(v >= 0.2 for v in thresholds.values())
    night, part = next(portfolios(df, g["test_start"], g["test_start"]))
    error = part.copy()
    error["adr"] = error["adr"] * (error["stays_in_weekend_nights"] + error["stays_in_week_nights"])
    assert drift(error[error["adr"] < 1000], ref)["adr"] > thresholds["adr"]
    assert drift(part, ref)["adr"] <= thresholds["adr"]


def test_labels_zonder_nachten_geeft_een_leesbare_fout(capsys):
    with pytest.raises(SystemExit) as error:
        main(["labels"])
    assert error.value.code == 2
    assert "--nights" in capsys.readouterr().err


def test_report_from_a_render_log(tmp_path):
    lines = [
        {"kind": "request", "status": 200, "latency_ms": 100, "k": {"City Hotel": 3}},
        {"kind": "request", "status": 200, "latency_ms": 300, "drift_psi": {"adr": 9.0}},
        {"kind": "request", "status": 422, "latency_ms": 0},
        {"kind": "prediction", "probability": 0.1},
        {"kind": "prediction", "probability": 0.3},
    ]
    now = datetime.now(UTC)
    text = "\n".join("Dec 22 07:00 PM [abc] " + json.dumps({"time": f"{now}", **r}) for r in lines)
    path = tmp_path / "render.log"
    path.write_text(text + "\nnot a log line", encoding="utf-8")

    result = report(read_jsonlog(path, now), {"adr": 3.0})

    assert (result["requests"], result["failed"], result["predictions"]) == (3, 1, 2)
    assert result["latency_ms"]["p50"] == 200
    assert result["probability"]["p50"] == 0.2
    assert [d["alert"] for d in result["drift"]] == ["drift in adr"]
