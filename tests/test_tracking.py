"""Experimenten vastleggen (taak 3.1): geen run zonder vooraf vastgelegde beslisregel."""

from pathlib import Path

import pytest
import yaml

from src.config import PROJECT
from src.serving.tracking import REQUIRED, check_experiment, flatten

# Deel 3: experimenten in MLflow. Alleen deel 2: pytest -m "not part3"
pytestmark = pytest.mark.part3

VALID = {
    "hypothesis": "h",
    "baseline": "b",
    "alternatives": ["a"],
    "metrics": {"ml": "m", "software": "s", "business": "b"},
    "decision_rule": "r",
}


@pytest.mark.parametrize("missing", REQUIRED)
def test_een_experiment_zonder_verplicht_veld_start_niet(missing):
    exp = {k: v for k, v in VALID.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        check_experiment(exp)


def test_alle_drie_de_metrieken_zijn_verplicht():
    with pytest.raises(ValueError, match="ml, software and business"):
        check_experiment({**VALID, "metrics": {"ml": "m"}})


@pytest.mark.parametrize(
    "path", sorted((PROJECT / "configs" / "experiments").glob("*.yaml")), ids=lambda p: Path(p).stem
)
def test_elke_vastgelegde_beschrijving_is_volledig(path):
    check_experiment(yaml.safe_load(path.read_text(encoding="utf-8")), path.stem)


def test_flatten():
    assert flatten({"a": {"b": 1, "c": {"d": "x"}}}) == {"a.b": "1", "a.c.d": "x"}
