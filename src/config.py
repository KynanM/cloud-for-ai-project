"""Read the configuration. No paths or parameters are hardcoded in the rest of the code."""

import os
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = PROJECT / "configs" / "default.yaml") -> dict:
    """Read the YAML config and make its paths absolute, so you can run from any folder."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["data"]["path"] = PROJECT / cfg["data"]["path"]
    cfg["data"]["example"] = PROJECT / cfg["data"]["example"]
    cfg["model"]["path"] = PROJECT / cfg["model"]["path"]
    cfg["model"]["advice_path"] = PROJECT / cfg["model"]["advice_path"]
    cfg["model"]["manifest_path"] = PROJECT / cfg["model"]["manifest_path"]
    # The published model (python -m src.serving.publish): OVERBOOKING_MODEL_DIR points to the
    # folder with model, advice settings and manifest. Holds for the API and for the command line.
    model_dir = os.environ.get("OVERBOOKING_MODEL_DIR")
    if model_dir:
        folder = Path(model_dir) if Path(model_dir).is_absolute() else PROJECT / model_dir
        cfg["model"]["path"] = folder / "model.joblib"
        cfg["model"]["advice_path"] = folder / "advice.json"
        cfg["model"]["manifest_path"] = folder / "manifest.json"
    cfg["results"] = PROJECT / cfg["results"]
    cfg["logs"] = PROJECT / cfg["logs"]
    return cfg


def all_features(cfg: dict) -> list[str]:
    """The columns the model learns from. `country` only when that feature is switched on."""
    country = ["country"] if cfg["features"]["use_country"] else []
    return cfg["features"]["numeric"] + cfg["features"]["categorical"] + country


# The rule of thumb picks its window (rule_of_thumb.window_months, all history by default) on
# the arrival date, so it needs those columns.
ARRIVAL = ["arrival_date_year", "arrival_date_month", "arrival_date_day_of_month"]


def input_columns(cfg: dict) -> list[str]:
    """What a model gets to see: the features plus the arrival date. Never the label.

    The pipelines pick their own features from this. Only the rule of thumb uses the arrival
    date, to determine its window.
    """
    return list(dict.fromkeys(all_features(cfg) + ARRIVAL))
