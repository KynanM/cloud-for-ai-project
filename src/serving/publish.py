"""Register and publish a trained model: MLflow registry, alias `champion`, export.

python -m src.serving.publish              # register models/, publish if the gates pass
python -m src.serving.publish --version 3  # rollback: alias back to version 3, and export
python -m src.serving.publish --items      # all versions, with their gates

`src.train` saves model, advice and manifest to models/. Publishing means:

1. log the three files as one MLflow run and register them as a new version of the model
   `overbooking`, with every gate as a tag;
2. only if all gates in the manifest passed (and were not skipped): set the alias `champion` on
   that version;
3. export the champion to models/active/: first completely to models/active.tmp/, and switch only
   when every file is there. A download that stops halfway leaves the previous version intact.
   The switch itself is two renames (see export()).

An API that runs with OVERBOOKING_MODEL_DIR=models/active only uses that folder; it does not need
MLflow.
"""

import argparse
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path

from ..config import PROJECT, load_config
from ..logbook import set_up_logging
from .tracking import experimentrun, mlflow

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

NAME = "overbooking"
ALIAS = "champion"
ACTIVE = PROJECT / "models" / "active"
FILES = {"model": "model.joblib", "advice": "advice.json", "manifest": "manifest.json"}
EXPERIMENT = {
    "hypothesis": "publication of a trained model",
    "baseline": "the previous champion",
    "alternatives": ["this model"],
    "metrics": {"ml": "gates", "software": "gates", "business": "gates"},
    "decision_rule": "alias champion only if all gates in the manifest passed",
}


def mlflow_name(name: str) -> str:
    """An MLflow name: only letters, digits, _ - . / and spaces (no é, comma or parentheses)."""
    ascii_ = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", ascii_)


def register(cfg: dict) -> tuple[int, bool]:
    """Log the three files and register a new version. Returns (version, all gates passed)."""
    manifest = json.loads(Path(cfg["model"]["manifest_path"]).read_text(encoding="utf-8"))
    gates = manifest.get("gates", [])
    passed = bool(gates) and all(p["passed"] for p in gates)
    passed &= not manifest.get("gates_skipped", False)
    mf = mlflow()
    with experimentrun("publication", manifest["run_id"], EXPERIMENT, cfg, allow_dirty=True) as run:
        for key in ("path", "advice_path", "manifest_path"):
            mf.log_artifact(str(cfg["model"][key]), "artifacts")
        mf.log_metrics({mlflow_name(f"gate.{p['name']}"): float(p["value"]) for p in gates})
        mf.set_tags({"run_id_manifest": manifest["run_id"], "all_gates_ok": str(passed)})
        source = f"{run.info.artifact_uri}/artifacts"
    client = mf.MlflowClient()
    # No MLflow "logged model": the three files belong together (manifest), as one folder
    if not client.search_registered_models(filter_string=f"name='{NAME}'"):
        client.create_registered_model(NAME, description="Advice k per hotel-night (overbooking)")
    version = client.create_model_version(NAME, source, run_id=run.info.run_id)
    for p in gates:
        client.set_model_version_tag(
            NAME,
            version.version,
            mlflow_name(f"gate.{p['name']}"),
            "ok" if p["passed"] else "FAILED",
        )
    client.set_model_version_tag(NAME, version.version, "run_id", manifest["run_id"])
    return int(version.version), passed


def set_champion(version: int) -> None:
    """Set the alias champion on a version in the registry (rollback)."""
    mlflow().MlflowClient().set_registered_model_alias(NAME, ALIAS, str(version))


def export(target: Path = ACTIVE) -> Path:
    """Download the champion to `target`, through a temporary folder.

    First everything to `<target>.tmp`, and switch only when every file is there. That switch is two
    renames (target → .old, .tmp → target): not atomic. If it stops exactly in between, `target` is
    missing for a moment and the previous version is in `<target>.old`.
    """
    mf = mlflow()
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(
            mf.artifacts.download_artifacts(artifact_uri=f"models:/{NAME}@{ALIAS}", dst_path=tmp)
        )
        source = (
            path if (path / "manifest.json").exists() else next(path.rglob("manifest.json")).parent
        )
        shutil.copytree(source, temporary)
    for name in FILES.values():
        if not (temporary / name).exists():
            shutil.rmtree(temporary)
            raise SystemExit(
                f"Export incomplete: {name} is missing. models/active/ was not touched."
            )
    old = target.with_name(target.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        os.replace(target, old)
    os.replace(temporary, target)
    if old.exists():
        shutil.rmtree(old)
    return target


def items() -> list[dict]:
    """All versions in the registry, and which one is the champion."""
    client = mlflow().MlflowClient()
    champion = None
    try:
        champion = client.get_model_version_by_alias(NAME, ALIAS).version
    except Exception:  # noqa: BLE001 - no champion yet
        pass
    out = []
    for v in sorted(client.search_model_versions(f"name='{NAME}'"), key=lambda v: int(v.version)):
        out.append({"version": int(v.version), "champion": v.version == champion, **v.tags})
    return out


def main(argv: list[str]) -> None:
    """python -m src.serving.publish: register and publish, rollback or list."""
    parser = argparse.ArgumentParser(description="Register and publish the model.")
    parser.add_argument("--config", default=PROJECT / "configs" / "default.yaml")
    parser.add_argument("--version", type=int, help="roll back to this version")
    parser.add_argument("--items", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_up_logging(cfg, "publish")
    if args.items:
        for row in items():
            # One JSON object per line: the output of the command, for a script; not a log line
            sys.stdout.write(json.dumps(row, ensure_ascii=False) + "\n")
        return
    if args.version is not None:
        set_champion(args.version)
        logger.info("Rollback: champion is now version %d", args.version)
    else:
        version, passed = register(cfg)
        if not passed:
            raise SystemExit(
                f"Version {version} registered, but not all gates passed: not published."
            )
        set_champion(version)
        logger.info("Version %d is the champion", version)
    export()
    logger.info("Exported to %s (the API: OVERBOOKING_MODEL_DIR=models/active)", ACTIVE)


if __name__ == "__main__":
    main(sys.argv[1:])
