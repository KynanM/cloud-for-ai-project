"""System test: from the raw CSV to the advice k, as the revenue manager gets it.

The other tests take one part at a time. These take the whole path: read and validate the CSV,
clean, derive the label, split, train, pass the gates, save, load again, predict new bookings, count
per night and give the advice. All of it in a temporary folder, so that models/ is not touched.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import PROJECT, input_columns, load_config
from src.data import load_data
from src.predict import advise, load_advice, load_model, run_job
from src.schema import INPUT_DATA
from src.serving.manifest import check
from src.train import build_and_save

# Every test here trains and starts the command line: outside the quick set (pytest -m "not slow")
pytestmark = pytest.mark.slow

NIGHT = "2017-08-15"
AS_OF = "2017-07-16"  # contract A: 30 days before the night


def config_in(folder: Path, **model) -> Path:
    """The default config, with model, advice and logs in `folder`, and optional changes."""
    settings = yaml.safe_load((PROJECT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    settings["logs"] = str(folder / "logs")
    settings["model"].update(
        path=str(folder / "model.joblib"),
        advice_path=str(folder / "advice.json"),
        manifest_path=str(folder / "manifest.json"),
        **model,
    )
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory, raw):
    """The whole path once, up to a saved model, for the tests in this module."""
    cfg = load_config(config_in(tmp_path_factory.mktemp("system")))
    result = build_and_save(raw, cfg)
    return cfg, result


def test_from_csv_to_advice_k(built):
    # Arrange: the saved model and advice, and new bookings from the booking system
    cfg, _ = built
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)

    # Act: the route of the command line and the API
    job = run_job(new, model, settings, cfg, pd.Timestamp(NIGHT), as_of=AS_OF)
    table = job.advice.set_index("hotel")

    # Assert: one advice per hotel, a whole number of rooms, within the limits
    assert table["bookings"].to_dict() == {"City Hotel": 62, "Resort Hotel": 14}
    assert table["k"].dtype.kind == "i"
    assert (table["k"] >= 0).all()
    assert (table["k"] <= table["maximum"]).all()
    # Never more rooms than are expected to come free (plus the rounding)
    assert (table["k"] <= table["expected"] + 0.5).all()
    assert ((table["expected"] >= 0) & (table["expected"] <= table["bookings"])).all()


def test_without_a_maximum_the_capacity_is_the_limit(built):
    cfg, _ = built
    assert cfg["advice"]["max_share"] is None
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)
    model = load_model(cfg["model"]["path"])
    table = run_job(new, model, settings, cfg, pd.Timestamp(NIGHT), as_of=AS_OF).advice

    expected = {hotel: int(np.floor(cap)) for hotel, cap in settings["capacity"].items()}
    assert table.set_index("hotel")["maximum"].to_dict() == expected
    # The estimated capacity: City 225.8 and Resort 184 rooms
    assert expected == {"City Hotel": 225, "Resort Hotel": 184}


def test_a_maximum_of_five_percent_is_still_possible(built):
    # If the hotel still wants a maximum, max_share in the config is enough
    cfg, _ = built
    cfg_5 = {**cfg, "advice": {**cfg["advice"], "max_share": 0.05}}
    # advise() and not run_job(): the test is about the maximum, not about schema and scope
    # (tests/test_job.py proves the same outcome as run_job)
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)
    table = advise(load_model(cfg["model"]["path"]), settings, new, cfg_5, night=NIGHT)

    expected = {hotel: int(np.floor(0.05 * cap)) for hotel, cap in settings["capacity"].items()}
    assert table.set_index("hotel")["maximum"].to_dict() == expected
    # The capacity from the data, compared with the proposal: City ±11, Resort ±9
    assert expected == {"City Hotel": 11, "Resort Hotel": 9}


def test_more_certainty_never_gives_more_rooms(built):
    cfg, _ = built
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)

    # advise() over all nights in the file: run_job() by definition advises for one night, and this
    # property has to hold for every night
    k = {}
    for confidence in [0.6, 0.8, 0.95]:
        cfg_z = {**cfg, "advice": {**cfg["advice"], "confidence": confidence}}
        k[confidence] = advise(model, settings, new, cfg_z)["k"].to_numpy()

    assert np.all(k[0.95] <= k[0.8])
    assert np.all(k[0.8] <= k[0.6])


def test_the_saved_model_passed_the_gates(built):
    cfg, result = built
    assert result["mae"] < result["mae_rule_of_thumb"]
    assert result["auc"] >= cfg["model"]["minimum_auc"]
    assert all(f >= 1 for f in result["factor"].values())


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"kind": "rule_of_thumb"}, "is below the minimum"),
        ({"kind": "rule_of_thumb", "minimum_auc": 0.0}, "not lower than that of the rule of thumb"),
    ],
)
def test_a_model_that_fails_the_gate_is_not_saved(raw, tmp_path, setting, message):
    # Arrange: the rule of thumb itself. It cannot beat itself
    cfg = load_config(config_in(tmp_path, **setting))

    # Act and Assert
    with pytest.raises(SystemExit, match=message):
        build_and_save(raw, cfg)
    assert not cfg["model"]["path"].exists()
    assert not cfg["model"]["advice_path"].exists()
    assert not cfg["model"]["manifest_path"].exists()


def test_the_command_line_from_csv_to_advice(tmp_path):
    # As in the README: `python -m src.train` and then `python -m src.predict`, as separate
    # processes. A model that was built in __main__ and cannot be loaded afterwards only shows up
    # this way. See src/features.py.
    config = config_in(tmp_path)
    run = {"cwd": PROJECT, "capture_output": True, "text": True, "timeout": 300}

    train = subprocess.run([sys.executable, "-m", "src.train", "--config", str(config)], **run)
    assert train.returncode == 0, train.stderr

    example = PROJECT / "data" / "new_bookings.csv"
    predict = subprocess.run(
        [sys.executable, "-m", "src.predict", str(example), "--config", str(config)], **run
    )
    assert predict.returncode == 0, predict.stderr
    assert "Advice for the night of 15-08-2017" in predict.stdout
    assert "City Hotel" in predict.stdout and "Resort Hotel" in predict.stdout
    # Every line is a log line, with level and module. The same lines are in the log file
    assert "INFO src.predict: Advice for the night of 15-08-2017" in predict.stdout
    assert "WARNING src.predict: The model was not trained on agent" in predict.stdout
    log_file = (tmp_path / "logs" / "predict.log").read_text(encoding="utf-8")
    assert "Advice for the night of 15-08-2017" in log_file
    assert "Validation: AUC" in (tmp_path / "logs" / "train.log").read_text(encoding="utf-8")


def test_manifest_ties_model_advice_and_config(built):
    # Round trip: what src.train saved belongs together
    cfg, result = built
    manifest = check(cfg)
    assert manifest["run_id"] == result["run_id"]
    assert manifest["run_id"] == load_advice(cfg["model"]["advice_path"])["run_id"]
    assert manifest["features"] == input_columns(cfg)
    assert len(manifest["dataset"]["sha256"]) == 64


def test_swapped_advice_is_refused(built, tmp_path):
    # Arrange: an advice with another spread factor, from another run
    cfg, _ = built
    strange = load_advice(cfg["model"]["advice_path"])
    strange["run_id"] = "one-other-run"
    strange["factor"] = {hotel: 1.0 for hotel in strange["factor"]}
    path = tmp_path / "advice.json"
    path.write_text(json.dumps(strange), encoding="utf-8")
    cfg_strange = {**cfg, "model": {**cfg["model"], "advice_path": path}}

    # Act and Assert
    with pytest.raises(SystemExit, match="advice file is not the one from run"):
        check(cfg_strange)


def test_a_changed_policy_setting_is_refused(built):
    # Someone lowers the certainty after the training, without evaluating again
    cfg, _ = built
    cfg_otherwise = {**cfg, "advice": {**cfg["advice"], "confidence": 0.6}}
    with pytest.raises(SystemExit, match="config changed"):
        check(cfg_otherwise)


def test_another_profit_curve_is_allowed(built):
    # What does not change the advice does not block predicting
    cfg, _ = built
    cfg_otherwise = {**cfg, "advice": {**cfg["advice"], "profit_curve": {"from": 0.1}}}
    check(cfg_otherwise)


@pytest.mark.parametrize(
    ("section", "setting", "message"),
    [
        # Policy: a risk limit that the model does not meet per hotel (City 6 %, Resort 16 %)
        ("advice", {"risk_limit": 0.01}, "too many City Hotel"),
        # Software: a model file over the limit
        ("gates", {"max_model_mb": 0.0001}, "model file"),
    ],
)
def test_policy_and_software_gates_stop_a_model(raw, tmp_path, section, setting, message):
    path = config_in(tmp_path)
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings[section].update(setting)
    path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    cfg = load_config(path)

    with pytest.raises(SystemExit, match=message):
        build_and_save(raw, cfg)
    assert not cfg["model"]["path"].exists()
    assert not cfg["model"]["manifest_path"].exists()


def test_the_manifest_contains_every_gate(built):
    cfg, _ = built
    manifest = json.loads(cfg["model"]["manifest_path"].read_text(encoding="utf-8"))
    kinds = {p["kind"] for p in manifest["gates"]}
    assert kinds == {"ml", "policy", "software"}
    assert all(p["passed"] for p in manifest["gates"])
    assert manifest["gates_skipped"] is False
