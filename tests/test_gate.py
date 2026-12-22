"""De performancepoort in CI moet ook kunnen falen (taak 5.8).

De meting zelf wordt vervangen door vaste tijden, zodat de test snel en deterministisch is; wat
getest wordt, is de beslissing: absolute grens (SLO) en relatieve grens (referentie × marge).
"""

import json

import numpy as np
import pytest

from benchmarks import gate

# Deel 3: de performancegate van de softwaremetriek. Alleen deel 2: pytest -m "not part3"
pytestmark = pytest.mark.part3


@pytest.fixture
def gate_run(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "OUT", tmp_path / "gate.json")
    monkeypatch.setattr(gate, "REFERENCE", tmp_path / "gate_reference.json")

    def set_values(times_ms, reference=None):
        monkeypatch.setattr(gate, "measure", lambda runs: np.full(runs, float(times_ms)))
        if reference is not None:
            (tmp_path / "gate_reference.json").write_text(
                json.dumps({gate.key(): reference}), encoding="utf-8"
            )
        return tmp_path / "gate.json"

    return set_values


def test_slaagt_binnen_beide_grenzen(gate_run):
    out = gate_run(50, reference=50)
    gate.main(["--runs", "5"])
    assert json.loads(out.read_text(encoding="utf-8"))["passed"]


def test_faalt_boven_de_slo(gate_run):
    out = gate_run(1200)
    with pytest.raises(SystemExit, match="Performancepoort gefaald"):
        gate.main(["--runs", "5"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert not result["absolute_ok"]


def test_faalt_bij_verslechtering_tegenover_de_referentie(gate_run):
    """Ruim onder de SLO, maar 2× trager dan de referentie: een regressie, dus rood."""
    out = gate_run(100, reference=50)
    with pytest.raises(SystemExit):
        gate.main(["--runs", "5"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["absolute_ok"] and not result["relative_ok"]


def test_referentie_voor_de_ci_runner_staat_vast():
    """Zonder referentie voor Linux zou de relatieve grens in CI nooit iets controleren."""
    references = json.loads(gate.REFERENCE.read_text(encoding="utf-8"))
    assert "Linux-x86_64" in references
