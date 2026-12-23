"""The API (part 3): contract, clean errors, and the same advice as the command line.

Lab 7: run pytest until it is green. Tested with FastAPI's TestClient, without a server.
"""

import json
import subprocess
import sys
import typing

import pandas as pd
import pytest

# TestClient needs httpx, and that is only in the dev lock: skip without httpx
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src import schema  # noqa: E402
from src.data import load_data  # noqa: E402
from src.predict import load_advice, load_model, run_job  # noqa: E402

# Every test here loads the API and starts a process: outside the quick set (pytest -m "not slow").
# Part 3: outside pytest -m "not part3"
pytestmark = [pytest.mark.slow, pytest.mark.part3]

NIGHT = "2017-08-15"
AS_OF = "2017-07-16"


@pytest.fixture(scope="module")
def client(cfg):
    if not cfg["model"]["manifest_path"].exists():
        pytest.skip("no trained model in models/: run python -m src.train first")
    from src.serving.api import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def bookings(cfg):
    df = load_data(cfg["data"]["example"], validate_with=None)
    columns = list(schema.INPUT_DATA.columns)
    return json.loads(df[columns].to_json(orient="records"))


def request(bookings, **extra):
    return {"night": NIGHT, "as_of": AS_OF, "bookings": bookings, **extra}


def test_root_redirects_to_the_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize(
    ("path", "model"),
    [("/advice", "AdviceRequest"), ("/probabilities", "ProbabilitiesRequest")],
)
def test_the_example_in_the_docs_works(client, path, model):
    example = client.get("/openapi.json").json()["components"]["schemas"][model]["example"]
    response = client.post(path, json=example)
    assert response.status_code == 200, response.text
    if path == "/advice":
        content = response.json()
        assert content["excluded"] == []
        assert content["advice"][0]["k"] >= 1


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert {"status", "run_id", "commit", "model"} <= set(response.json())


def test_health_shows_the_commit_from_render(client, monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc123")
    assert client.get("/health").json()["commit"] == "abc123"


def test_advice_is_that_of_the_command_line(client, bookings, cfg):
    response = client.post("/advice", json=request(bookings))
    assert response.status_code == 200, response.text
    content = response.json()

    df = load_data(cfg["data"]["example"], validate_with=None)
    job = run_job(
        df,
        load_model(cfg["model"]["path"]),
        load_advice(cfg["model"]["advice_path"]),
        cfg,
        pd.Timestamp(NIGHT),
    )
    expected = {r.hotel: int(r.k) for r in job.advice.itertuples()}
    assert {a["hotel"]: a["k"] for a in content["advice"]} == expected
    assert content["excluded"] == []
    assert content["latency_ms"] > 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hotel", "Motel"),
        ("adr", 50_000),
        ("lead_time", -1),
        ("arrival_date_month", "Juli"),
        ("meal", "XX"),
        ("is_repeated_guest", 2),
        ("lead_time", "many"),
        ("stays_in_weekend_nights", schema.MAX_STAY + 1),
        ("stays_in_week_nights", 10**12),
    ],
)
def test_invalid_field_gives_422_with_the_field_name(client, bookings, field, value):
    broken = [dict(b) for b in bookings]
    broken[3][field] = value
    response = client.post("/advice", json=request(broken))
    assert response.status_code == 422
    content = response.json()
    assert content["error"] == "invalid input"
    assert any(f"bookings.3.{field}" == f["field"] for f in content["fields"])
    assert "Traceback" not in response.text


@pytest.mark.parametrize("night", ["0001-01-01", "2014-12-31", "2101-01-01"])
def test_night_out_of_range_gives_422(client, bookings, night):
    response = client.post("/advice", json={"night": night, "bookings": bookings})
    assert response.status_code == 422
    assert [f["field"] for f in response.json()["fields"]] == ["night"]


def test_the_longest_allowed_stay_gives_an_advice(client, bookings):
    longest = [dict(b) for b in bookings]
    longest[0]["stays_in_week_nights"] = schema.MAX_STAY
    assert client.post("/advice", json=request(longest)).status_code == 200


def test_missing_field(client, bookings):
    broken = [dict(b) for b in bookings]
    del broken[0]["adr"]
    response = client.post("/advice", json=request(broken))
    assert response.status_code == 422
    assert any(f["field"] == "bookings.0.adr" for f in response.json()["fields"])


def test_not_json(client):
    response = client.post(
        "/advice", content=b"not json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert "Traceback" not in response.text


def test_empty_list(client):
    response = client.post("/advice", json=request([]))
    assert response.status_code == 422


def test_out_of_scope_is_excluded_with_a_reason(client, bookings):
    mixed = [dict(b) for b in bookings]
    mixed[0]["deposit_type"] = "Non Refund"
    mixed[1]["lead_time"] = 10
    response = client.post("/advice", json=request(mixed))
    assert response.status_code == 200
    reasons = {u["row"]: u["reason"] for u in response.json()["excluded"]}
    assert reasons == {0: "non_refund", 1: "lead_time_below_horizon"}


def test_as_of_outside_contract_a(client, bookings):
    response = client.post("/advice", json=request(bookings, as_of="2017-08-01"))
    assert response.status_code == 422
    assert response.json()["reason"] == "as_of_not_contract_a"


def test_probabilities(client, bookings):
    response = client.post("/probabilities", json={"bookings": bookings[:5]})
    assert response.status_code == 200
    probabilities = response.json()["probabilities"]
    assert len(probabilities) == 5 and all(0 <= p <= 1 for p in probabilities)


def literal_values(annotation) -> set:
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) is typing.Literal:
        return set(args)
    return set().union(*(literal_values(a) for a in args)) if args else set()


def test_pydantic_and_pandera_say_the_same():
    # Two layers of validation may not drift apart: the same columns, the same allowed values
    from src.serving.api import Booking

    fields = Booking.model_fields
    assert set(fields) == set(schema.INPUT_DATA.columns)
    for name, column in schema.INPUT_DATA.columns.items():
        for check in column.checks:
            stat = check.statistics
            if "allowed_values" in stat:
                assert literal_values(fields[name].annotation) == set(stat["allowed_values"]), name
        assert (fields[name].default is None) == column.nullable, name


def test_the_api_does_not_load_the_training_code():
    # In a separate process: in this test session, other tests have already loaded src.train
    code = "import sys, src.serving.api; print('src.train' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
