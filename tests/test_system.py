"""Systeemtest: van de ruwe csv tot het advies k, zoals de revenue manager het krijgt.

De andere tests nemen één stuk apart. Deze nemen de hele weg: csv inlezen en valideren,
opschonen, label afleiden, splitsen, trainen, door de poorten, wegschrijven, terugladen,
nieuwe boekingen voorspellen, per nacht tellen en het advies geven. Alles in een tijdelijke map,
zodat models/ niet aangeraakt wordt.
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

# Elke test hier traint en start de opdrachtregel: buiten de snelle set (pytest -m "not traag")
pytestmark = pytest.mark.slow

NIGHT = "2017-08-15"
AS_OF = "2017-07-16"  # contract A: 30 dagen vóór de nacht


def config_in(folder: Path, **model) -> Path:
    """De standaardconfig, met model, advies en logs in `folder`, en eventueel iets anders."""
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
    """Eén keer de hele weg tot een weggeschreven model, voor de tests in deze module."""
    cfg = load_config(config_in(tmp_path_factory.mktemp("system")))
    result = build_and_save(raw, cfg)
    return cfg, result


def test_van_csv_tot_advies_k(built):
    # Arrange: het weggeschreven model en advies, en nieuwe boekingen uit het boekingssysteem
    cfg, _ = built
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)

    # Act: de route van de opdrachtregel en de API
    job = run_job(new, model, settings, cfg, pd.Timestamp(NIGHT), as_of=AS_OF)
    table = job.advice.set_index("hotel")

    # Assert: per hotel één advies, een geheel aantal kamers, binnen de grenzen
    assert table["bookings"].to_dict() == {"City Hotel": 62, "Resort Hotel": 14}
    assert table["k"].dtype.kind == "i"
    assert (table["k"] >= 0).all()
    assert (table["k"] <= table["maximum"]).all()
    # Nooit meer kamers dan er verwacht worden vrij te komen (plus de afronding)
    assert (table["k"] <= table["expected"] + 0.5).all()
    assert ((table["expected"] >= 0) & (table["expected"] <= table["bookings"])).all()


def test_zonder_maximum_is_de_capaciteit_de_grens(built):
    cfg, _ = built
    assert cfg["advice"]["max_share"] is None
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)
    model = load_model(cfg["model"]["path"])
    table = run_job(new, model, settings, cfg, pd.Timestamp(NIGHT), as_of=AS_OF).advice

    expected = {hotel: int(np.floor(cap)) for hotel, cap in settings["capacity"].items()}
    assert table.set_index("hotel")["maximum"].to_dict() == expected
    # De geschatte capaciteit: City 225,8 en Resort 184 kamers
    assert expected == {"City Hotel": 225, "Resort Hotel": 184}


def test_een_maximum_van_vijf_procent_kan_nog_altijd(built):
    # Wil het hotel toch een maximum, dan volstaat max_share in de config
    cfg, _ = built
    cfg_5 = {**cfg, "advice": {**cfg["advice"], "max_share": 0.05}}
    # advise() en niet run_job(): de test gaat over het maximum, niet over schema en scope
    # (dezelfde uitkomst als run_job bewijst tests/test_job.py)
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)
    table = advise(load_model(cfg["model"]["path"]), settings, new, cfg_5, night=NIGHT)

    expected = {hotel: int(np.floor(0.05 * cap)) for hotel, cap in settings["capacity"].items()}
    assert table.set_index("hotel")["maximum"].to_dict() == expected
    # De capaciteit uit de data, vergeleken met het voorstel: City ±11, Resort ±9
    assert expected == {"City Hotel": 11, "Resort Hotel": 9}


def test_meer_zekerheid_geeft_nooit_meer_kamers(built):
    cfg, _ = built
    model = load_model(cfg["model"]["path"])
    settings = load_advice(cfg["model"]["advice_path"])
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)

    # advise() over alle nachten van het bestand: run_job() adviseert per definitie voor
    # één nacht, en deze eigenschap moet voor elke nacht gelden
    k = {}
    for confidence in [0.6, 0.8, 0.95]:
        cfg_z = {**cfg, "advice": {**cfg["advice"], "confidence": confidence}}
        k[confidence] = advise(model, settings, new, cfg_z)["k"].to_numpy()

    assert np.all(k[0.95] <= k[0.8])
    assert np.all(k[0.8] <= k[0.6])


def test_het_weggeschreven_model_haalde_de_poorten(built):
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
def test_wie_de_poort_niet_haalt_wordt_niet_weggeschreven(raw, tmp_path, setting, message):
    # Arrange: de vuistregel zelf. Die kan zichzelf niet verslaan
    cfg = load_config(config_in(tmp_path, **setting))

    # Act en Assert
    with pytest.raises(SystemExit, match=message):
        build_and_save(raw, cfg)
    assert not cfg["model"]["path"].exists()
    assert not cfg["model"]["advice_path"].exists()
    assert not cfg["model"]["manifest_path"].exists()


def test_de_opdrachtregel_van_csv_tot_advies(tmp_path):
    # Zoals in de README: `python -m src.train` en daarna `python -m src.predict`, als aparte
    # processen. Een model dat in __main__ gebouwd is en daarna niet meer te laden is, valt
    # alleen zo op. Zie src/features.py.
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
    # Elke regel is een logregel, met niveau en module. Dezelfde regels staan in het logbestand
    assert "INFO src.predict: Advice for the night of 15-08-2017" in predict.stdout
    assert "WARNING src.predict: The model was not trained on agent" in predict.stdout
    log_file = (tmp_path / "logs" / "predict.log").read_text(encoding="utf-8")
    assert "Advice for the night of 15-08-2017" in log_file
    assert "Validation: AUC" in (tmp_path / "logs" / "train.log").read_text(encoding="utf-8")


def test_manifest_bindt_model_advies_en_config(built):
    # Roundtrip: wat src.train wegschreef, hoort bij elkaar
    cfg, result = built
    manifest = check(cfg)
    assert manifest["run_id"] == result["run_id"]
    assert manifest["run_id"] == load_advice(cfg["model"]["advice_path"])["run_id"]
    assert manifest["features"] == input_columns(cfg)
    assert len(manifest["dataset"]["sha256"]) == 64


def test_verwisseld_advies_wordt_geweigerd(built, tmp_path):
    # Arrange: een advies met een andere spreidingsfactor, van een andere run
    cfg, _ = built
    strange = load_advice(cfg["model"]["advice_path"])
    strange["run_id"] = "one-other-run"
    strange["factor"] = {hotel: 1.0 for hotel in strange["factor"]}
    path = tmp_path / "advice.json"
    path.write_text(json.dumps(strange), encoding="utf-8")
    cfg_strange = {**cfg, "model": {**cfg["model"], "advice_path": path}}

    # Act en Assert
    with pytest.raises(SystemExit, match="advice file is not the one from run"):
        check(cfg_strange)


def test_gewijzigde_beleidsinstelling_wordt_geweigerd(built):
    # Iemand zet de zekerheid lager na het trainen, zonder opnieuw te beoordelen
    cfg, _ = built
    cfg_otherwise = {**cfg, "advice": {**cfg["advice"], "confidence": 0.6}}
    with pytest.raises(SystemExit, match="config changed"):
        check(cfg_otherwise)


def test_een_andere_winstcurve_mag_wel(built):
    # Wat niets verandert aan het advies, blokkeert het voorspellen niet
    cfg, _ = built
    cfg_otherwise = {**cfg, "advice": {**cfg["advice"], "profit_curve": {"from": 0.1}}}
    check(cfg_otherwise)


@pytest.mark.parametrize(
    ("section", "setting", "message"),
    [
        # Beleid: een risicogrens die het model per hotel niet haalt (City 6 %, Resort 16 %)
        ("advice", {"risk_limit": 0.01}, "too many City Hotel"),
        # Software: een modelbestand dat de grens overschrijdt
        ("gates", {"max_model_mb": 0.0001}, "model file"),
    ],
)
def test_beleids_en_softwarepoort_houden_een_model_tegen(raw, tmp_path, section, setting, message):
    path = config_in(tmp_path)
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings[section].update(setting)
    path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    cfg = load_config(path)

    with pytest.raises(SystemExit, match=message):
        build_and_save(raw, cfg)
    assert not cfg["model"]["path"].exists()
    assert not cfg["model"]["manifest_path"].exists()


def test_het_manifest_bevat_elke_poort(built):
    cfg, _ = built
    manifest = json.loads(cfg["model"]["manifest_path"].read_text(encoding="utf-8"))
    kinds = {p["kind"] for p in manifest["gates"]}
    assert kinds == {"ml", "policy", "software"}
    assert all(p["passed"] for p in manifest["gates"])
    assert manifest["gates_skipped"] is False
