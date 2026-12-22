"""The MLflow registry: the champion is the saved model, and only if every gate passed.

MLflow runs on a temporary sqlite database: the real mlflow.db is not touched.
"""

import json

import numpy as np
import pytest

from src.config import input_columns, load_config
from src.predict import load_model
from src.serving import registry
from src.train import build_and_save, splits
from tests.test_system import config_in

pytestmark = [pytest.mark.slow, pytest.mark.part3]
mlflow = pytest.importorskip("mlflow")  # only in the dev lock


@pytest.fixture(scope="module")
def trained(tmp_path_factory, raw, df):
    folder = tmp_path_factory.mktemp("registry")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (folder / "mlflow.db").as_posix())
        mp.chdir(folder)  # MLflow writes the model files to ./mlruns
        cfg = load_config(config_in(folder))
        build_and_save(raw, cfg)
        parts = splits(df, cfg)
        yield cfg, parts, registry.log_run("boosting", df, parts, cfg)


def test_champion_gives_the_same_probabilities_as_the_saved_model(trained):
    cfg, parts, run_id = trained
    X = parts["validation"][input_columns(cfg)]

    version, champion = registry.register(run_id, X.head(5), cfg)

    assert champion
    alias = mlflow.MlflowClient().get_model_version_by_alias(registry.NAME, registry.ALIAS)
    assert str(alias.version) == version
    loaded = mlflow.sklearn.load_model(f"models:/{registry.NAME}@{registry.ALIAS}")
    saved = load_model(cfg["model"]["path"])
    np.testing.assert_array_equal(loaded.predict_proba(X), saved.predict_proba(X))


def test_a_failed_gate_never_becomes_champion(trained, tmp_path):
    cfg, parts, run_id = trained
    manifest = json.loads(cfg["model"]["manifest_path"].read_text(encoding="utf-8"))
    manifest["gates"][0]["passed"] = False
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    failed = {**cfg, "model": {**cfg["model"], "manifest_path": path}}

    version, champion = registry.register(
        run_id, parts["validation"][input_columns(cfg)].head(5), failed
    )

    assert not champion
    aliases = mlflow.MlflowClient().get_model_version(registry.NAME, version).aliases
    assert registry.ALIAS not in aliases


def test_a_run_holds_settings_metrics_and_commit(trained):
    _, _, run_id = trained
    run = mlflow.get_run(run_id)
    assert run.data.params["kind"] == "boosting"
    assert {"validation_mae", "validation_auc"} <= set(run.data.metrics)
    assert run.data.tags["commit"]
