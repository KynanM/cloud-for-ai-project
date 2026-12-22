"""Publiceren (taak 5.3): registry met alias, export via een tijdelijke map, rollback.

MLflow draait hier op een tijdelijke sqlite-database: de echte mlflow.db blijft onaangeroerd.
"""

import json
import shutil

import pytest

from src.config import load_config
from src.serving import publish
from src.train import build_and_save
from tests.test_system import config_in

# Elke test hier traint en schrijft naar MLflow: buiten de snelle set (pytest -m "not traag")
pytestmark = [pytest.mark.slow, pytest.mark.part3]  # deel 3: MLflow-registry en export
pytest.importorskip("mlflow")  # staat alleen in de dev-lock


@pytest.fixture(scope="module")
def environment(tmp_path_factory, raw):
    folder = tmp_path_factory.mktemp("publish")
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (folder / "mlflow.db").as_posix())
    mp.setattr("src.serving.tracking.ARTIFACTS", folder / "mlartifacts")
    cfg = load_config(config_in(folder))
    build_and_save(raw, cfg)
    yield cfg, folder
    mp.undo()


def test_publiceren_en_exporteren(environment):
    cfg, folder = environment
    version, passed = publish.register(cfg)
    assert passed
    publish.set_champion(version)
    target = publish.export(folder / "active")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == json.loads(cfg["model"]["manifest_path"].read_text())["run_id"]
    assert {p.name for p in target.iterdir()} >= {"model.joblib", "advice.json", "manifest.json"}


def test_een_gefaalde_poort_wordt_niet_gepubliceerd(environment, tmp_path):
    cfg, _ = environment
    copy = tmp_path / "manifest.json"
    manifest = json.loads(cfg["model"]["manifest_path"].read_text(encoding="utf-8"))
    manifest["gates"][0]["passed"] = False
    copy.write_text(json.dumps(manifest), encoding="utf-8")
    cfg_bad = {**cfg, "model": {**cfg["model"], "manifest_path": copy}}
    _, passed = publish.register(cfg_bad)
    assert not passed


def test_een_onderbroken_export_laat_de_vorige_staan(environment, monkeypatch):
    cfg, folder = environment
    version, _ = publish.register(cfg)
    publish.set_champion(version)
    target = publish.export(folder / "active")
    before = (target / "manifest.json").read_bytes()

    original = shutil.copytree

    def broken_copying(source, target_dir, *a, **k):
        original(source, target_dir, *a, **k)
        (target_dir / "model.joblib").unlink()  # alsof de download halverwege stopte

    monkeypatch.setattr(publish.shutil, "copytree", broken_copying)
    with pytest.raises(SystemExit, match="incomplete"):
        publish.export(folder / "active")
    assert (target / "manifest.json").read_bytes() == before
    assert (target / "model.joblib").exists()


def test_rollback_zet_de_alias_terug(environment):
    cfg, _ = environment
    first, _ = publish.register(cfg)
    second, _ = publish.register(cfg)
    publish.set_champion(second)
    publish.set_champion(first)
    versions = {v["version"]: v["champion"] for v in publish.items()}
    assert versions[first] is True
    assert versions[second] is False
