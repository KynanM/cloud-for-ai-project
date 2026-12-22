"""De kern van een adviesjob (src.predict.run_job): gedeeld door de opdrachtregel en de API.

Getest op vorm en invarianten: elke fase gemeten, één keer voorspellen, zelfde advies als
`advise()`, een advies dat het schema haalt, en een nette fout bij ongeldige invoer.
"""

import json
import subprocess
import sys
from unittest import mock

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import nights, schema
from src.config import PROJECT
from src.data import InvalidDataError, load_data
from src.predict import (
    advise,
    advise_from_probabilities,
    load_advice,
    load_model,
    predict_probabilities,
    run_job,
)
from src.serving.timing import Timing

NIGHT = pd.Timestamp("2017-08-15")
PHASES = {"schema", "scope", "predict", "aggregate", "advice", "validate_advice"}


@pytest.fixture(scope="module")
def components(cfg):
    if not cfg["model"]["path"].exists():
        pytest.skip("geen getraind model in models/: eerst python -m src.train")
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=None)
    return model, settings, new


def test_elke_fase_wordt_gemeten(components, cfg):
    model, settings, new = components
    timing = Timing()
    job = run_job(new, model, settings, cfg, NIGHT, timing)
    table, probabilities = job.advice, job.probabilities
    result = timing.to_dict()

    assert PHASES <= set(result["phases_ms"])
    assert sum(result["phases_ms"].values()) <= result["total_ms"]
    assert result["peak_rss_mb"] > 0
    assert result["n_bookings"] == len(new) == len(probabilities)
    assert result["n_booking_nights"] >= result["n_bookings"]
    schema.ADVICE.validate(table)


def test_zelfde_advies_als_adviseer(components, cfg):
    model, settings, new = components
    table = run_job(new, model, settings, cfg, NIGHT).advice

    pd.testing.assert_frame_equal(table, advise(model, settings, new, cfg, NIGHT))
    pd.testing.assert_frame_equal(
        table,
        advise_from_probabilities(
            predict_probabilities(model, new, cfg), settings, new, cfg, NIGHT
        ),
    )


def test_een_job_voorspelt_precies_een_keer(components, cfg, monkeypatch):
    # Taak 1.5 (E1): vroeger voorspelde de opdrachtregel twee keer dezelfde kansen
    model, settings, new = components
    original = Pipeline.predict_proba
    calls = []

    def count(self, X, **kwargs):
        calls.append(len(X))
        return original(self, X, **kwargs)

    monkeypatch.setattr(Pipeline, "predict_proba", count)
    run_job(new, model, settings, cfg, NIGHT)

    assert calls == [len(new)]


def test_ongeldige_invoer_geeft_een_nette_fout(components, cfg):
    model, settings, new = components
    broken = new.copy()
    broken.loc[0, "hotel"] = "Motel"
    broken.loc[1, "adr"] = 50_000.0

    with pytest.raises(InvalidDataError) as error:
        run_job(broken, model, settings, cfg, NIGHT)

    columns = {f["column"] for f in error.value.errors}
    assert {"hotel", "adr"} <= columns
    assert "does not match the schema" in str(error.value)


@pytest.mark.slow
def test_opdrachtregel_schrijft_advies_en_metingen(tmp_path, cfg):
    if not cfg["model"]["path"].exists():
        pytest.skip("geen getraind model in models/")
    output, timings = tmp_path / "advice.csv", tmp_path / "metrics.json"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.predict",
            str(PROJECT / "data" / "new_bookings.csv"),
            "--output",
            str(output),
            "--metrics-json",
            str(timings),
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr

    advice = pd.read_csv(output, parse_dates=["night"])
    schema.ADVICE.validate(advice)
    result = json.loads(timings.read_text(encoding="utf-8"))
    assert {"read", "load_model_phase", "write"} | PHASES <= set(result["phases_ms"])
    assert result["night"] == "2017-08-15"


def test_de_aggregatie_loopt_via_de_route_voor_een_nacht(components, cfg, monkeypatch):
    # E9 (benchmarks/software_experiments.py) vervangt precies nachten._one_night om de oude
    # route te meten. Neemt run_job() een andere route, dan meet E9 stil twee keer hetzelfde.
    model, settings, new = components
    spy = mock.Mock(wraps=nights._one_night)
    monkeypatch.setattr(nights, "_one_night", spy)

    run_job(new, model, settings, cfg, NIGHT)

    assert spy.call_count == 1


@pytest.mark.slow
@pytest.mark.parametrize(
    "make_broken",
    [
        pytest.param(lambda d: d.drop(columns=["market_segment"]), id="kolom ontbreekt"),
        pytest.param(lambda d: d.assign(arrival_date_month="Febtember"), id="maand bestaat niet"),
    ],
)
def test_opdrachtregel_geeft_een_nette_schemafout(tmp_path, cfg, make_broken):
    # Het schema komt eerst: geen KeyError of datumfout uit een latere stap, geen stacktrace
    if not cfg["model"]["path"].exists():
        pytest.skip("geen getraind model in models/")
    path = tmp_path / "broken.csv"
    make_broken(pd.read_csv(PROJECT / "data" / "new_bookings.csv")).to_csv(path, index=False)

    run = subprocess.run(
        [sys.executable, "-m", "src.predict", str(path)],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert run.returncode != 0
    assert "does not match the schema" in run.stderr
    assert "Traceback" not in run.stderr
