"""The manifest: which model belongs to which advice settings, which config and which data.

`src.train` saves three files: the model, the advice settings (spread factor and capacity) and this
manifest. `src.predict` only loads them together if they belong together. The advice the hotel gets
then uses exactly the settings the model was assessed with.

No extra platform: a JSON file next to the model, with hashes.
"""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from ..config import PROJECT, input_columns

# What determines the behaviour of model and advice. Paths, logs, the profit curve and the
# sensitivity analysis are not included: they change nothing about what the hotel gets to see.
POLICY = ["target", "label", "cleaning", "features", "split", "rule_of_thumb", "evaluation"]
ADVICE = ["confidence", "capacity_percentile", "max_share"]
MODEL = ["kind", "seed", "logreg", "boosting"]
LIBRARIES = ["pandas", "numpy", "scikit-learn", "pandera", "scipy", "joblib"]


def file_hash(path: str | Path) -> str:
    """sha256 of a file, read in blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config_hash(cfg: dict) -> str:
    """A hash of the parts of the config that determine model and advice."""
    part = {key: cfg[key] for key in POLICY if key in cfg}
    part["advice"] = {key: cfg["advice"][key] for key in ADVICE}
    part["model"] = {key: cfg["model"][key] for key in MODEL if key in cfg["model"]}
    text = json.dumps(part, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def commit() -> str:
    """The git commit of the code, with `+modified` if `src/` or `configs/` have uncommitted
    changes. Documentation and results do not count: they change nothing about the model.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "configs"],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("+modified" if dirty else "")


def versions() -> dict[str, str]:
    """The versions of Python and the libraries that determine model and advice."""
    out = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def make_manifest(cfg: dict, raw: pd.DataFrame, g: dict) -> dict:
    """Everything needed to find a run again and repeat it. Without the file hashes: src.train adds
    those once model and advice are saved.
    """
    created = datetime.now(UTC)
    chash = config_hash(cfg)
    return {
        "run_id": f"{created:%Y%m%dT%H%M%S}-{chash[:8]}",
        "created": created.isoformat(timespec="seconds"),
        "commit": commit(),
        "dataset": {
            "path": str(Path(cfg["data"]["path"]).relative_to(PROJECT))
            if Path(cfg["data"]["path"]).is_relative_to(PROJECT)
            else str(cfg["data"]["path"]),
            "sha256": file_hash(cfg["data"]["path"]),
            "rows": len(raw),
        },
        "config_hash": chash,
        "model": cfg["model"]["kind"],
        "features": input_columns(cfg),
        "train_period": {
            "training_end": f"{g['training_end']:%Y-%m-%d}",
            "retraining_end": f"{g['retraining_end']:%Y-%m-%d}",
        },
        "confidence": cfg["advice"]["confidence"],
        "libraries": versions(),
    }


def check(cfg: dict) -> dict:
    """Load the manifest and stop with a clear message if something does not belong together.

    Checked: the model and advice files are those of this run (hash), the advice refers to the
    same run, and the config still determines model and advice in the same way.
    """
    path = Path(cfg["model"]["manifest_path"])
    if not path.exists():
        raise SystemExit(f"No manifest in {path}. Train again with python -m src.train.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    advice = json.loads(Path(cfg["model"]["advice_path"]).read_text(encoding="utf-8"))

    errors = []
    for name, key in [("model", "path"), ("advice", "advice_path")]:
        if file_hash(cfg["model"][key]) != manifest["files"][name]:
            errors.append(f"the {name} file is not the one from run {manifest['run_id']}")
    if advice.get("run_id") != manifest["run_id"]:
        errors.append(
            f"the advice belongs to run {advice.get('run_id')},"
            f" the manifest to {manifest['run_id']}"
        )
    if manifest["features"] != input_columns(cfg):
        errors.append("the features in the config are not those the model was trained with")
    if manifest["config_hash"] != config_hash(cfg):
        errors.append("the config changed since training (features, label, split, advice or model)")
    if errors:
        raise SystemExit(
            "Model, advice and config do not belong together:\n  "
            + "\n  ".join(errors)
            + "\nTrain again with python -m src.train."
        )
    return manifest
