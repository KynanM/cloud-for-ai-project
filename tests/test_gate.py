"""The performance gate in the CI must also be able to fail.

Fixed times replace the measurement itself, so that the test is fast and deterministic. What is
tested is the decision: the absolute limit (SLO) and the relative limit (reference × margin).
"""

import json

import numpy as np
import pytest

from benchmarks import gate

# Part 3: the performance gate of the software metric. Only part 2: pytest -m "not part3"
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


def test_passes_within_both_limits(gate_run):
    out = gate_run(50, reference=50)
    gate.main(["--runs", "5"])
    assert json.loads(out.read_text(encoding="utf-8"))["passed"]


def test_fails_above_the_slo(gate_run):
    out = gate_run(1200)
    with pytest.raises(SystemExit, match="Performance gate failed"):
        gate.main(["--runs", "5"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert not result["absolute_ok"]


def test_fails_when_worse_than_the_reference(gate_run):
    """Far below the SLO, but 2× slower than the reference: a regression, so red."""
    out = gate_run(100, reference=50)
    with pytest.raises(SystemExit):
        gate.main(["--runs", "5"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["absolute_ok"] and not result["relative_ok"]


def test_reference_for_the_ci_runner_is_fixed():
    """Without a reference for Linux, the relative limit would never check anything in the CI."""
    references = json.loads(gate.REFERENCE.read_text(encoding="utf-8"))
    assert "Linux-x86_64" in references
