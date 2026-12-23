"""Error behaviour through the API: every case from benchmarks/bench_error_behaviour.py.

The command line runs in benchmarks/bench_error_behaviour.py (one process per case, too slow for
every test run); here one command line case of each kind.
"""

import pytest

from benchmarks.bench_error_behaviour import CASES, assess, bookings, via_api, via_cli

# Every test here starts the command line per case: outside the quick set (pytest -m "not slow")
pytestmark = [pytest.mark.slow, pytest.mark.part3]  # part 3: error behaviour through the API
pytest.importorskip("httpx")  # only in the dev lock


@pytest.fixture(scope="module")
def client(cfg):
    if not cfg["model"]["manifest_path"].exists():
        pytest.skip("no trained model in models/: run python -m src.train first")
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
        pytest.skip("no trained model in models/")
    case = next(g for g in CASES if g.name == name)
    outcome = via_cli(case, basis, tmp_path)
    assert assess(case, outcome), outcome
