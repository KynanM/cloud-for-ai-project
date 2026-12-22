"""Foutgedrag via de API (taak 2.4): elk geval uit benchmarks/bench_error_behaviour.py.

De opdrachtregel draait in benchmarks/bench_error_behaviour.py (een proces per geval, te traag voor
elke testrun); hier één CLI-geval van elke soort.
"""

import pytest

from benchmarks.bench_error_behaviour import CASES, assess, bookings, via_api, via_cli

# Elke test hier start de opdrachtregel per geval: buiten de snelle set (pytest -m "not traag")
pytestmark = [pytest.mark.slow, pytest.mark.part3]  # deel 3: foutgedrag via de API
pytest.importorskip("httpx")  # staat alleen in de dev-lock


@pytest.fixture(scope="module")
def client(cfg):
    if not cfg["model"]["manifest_path"].exists():
        pytest.skip("geen getraind model in models/: eerst python -m src.train")
    from fastapi.testclient import TestClient

    from src.serving.api import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def basis():
    return bookings()


@pytest.mark.parametrize("case", CASES, ids=[g.name for g in CASES])
def test_api(client, basis, case):
    outcome = via_api(client, case, basis)
    assert assess(case, outcome), outcome
    assert not outcome["traceback"]


@pytest.mark.parametrize("name", ["non_refund", "february_31", "as_of_error"])
def test_cli(cfg, basis, tmp_path, name):
    if not cfg["model"]["manifest_path"].exists():
        pytest.skip("geen getraind model in models/")
    case = next(g for g in CASES if g.name == name)
    outcome = via_cli(case, basis, tmp_path)
    assert assess(case, outcome), outcome
