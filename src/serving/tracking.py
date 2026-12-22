"""Record experiments in MLflow: hypothesis, decision rule, config, code and the three metrics.

Every experiment has a description (configs/experiments/<name>.yaml) with these required fields:
hypothesis, baseline, alternatives, metrics (ml, software, business) and decision_rule. It is
committed before the experiment runs; a run without a decision rule does not start.

    with experimentrun("e1_double_inference", "reused probabilities", exp, cfg) as run:
        mlflow.log_metric("software.p95_ms", 123.4)
        log_table(table, "result.csv")

The tracking server: MLFLOW_TRACKING_URI, or by default a sqlite file in the project folder
(mlflow.db, not committed). `python -m src.serving.tracking export` writes all runs to
results/runs.csv, so the evidence can be read in the repository without MLflow.
"""

import contextlib
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from ..config import PROJECT, load_config
from ..logbook import set_up_logging
from .manifest import file_hash, versions

REQUIRED = ["hypothesis", "baseline", "alternatives", "metrics", "decision_rule"]
DEFAULT_URI = "sqlite:///" + (PROJECT / "mlflow.db").as_posix()
ARTIFACTS = PROJECT / "mlartifacts"
EXPORT = PROJECT / "results" / "runs.csv"

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)


def mlflow():
    """Load MLflow only when needed: the API and src.predict run without it."""
    import mlflow as mf

    mf.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    return mf


def load_experiment(name: str) -> dict:
    """The description from configs/experiments/<name>.yaml, recorded in advance, checked."""
    path = PROJECT / "configs" / "experiments" / f"{name}.yaml"
    exp = yaml.safe_load(path.read_text(encoding="utf-8"))
    check_experiment(exp, name)
    return exp


def check_experiment(exp: dict, name: str = "experiment") -> None:
    """Fail if a required field (hypothesis, decision_rule, ...) is empty."""
    missing = [key for key in REQUIRED if not exp.get(key)]
    if missing:
        raise ValueError(f"{name}: must be recorded in advance, but is empty: {missing}")
    if not {"ml", "software", "business"} <= set(exp["metrics"]):
        raise ValueError(f"{name}: metrics must name ml, software and business")


def code_status() -> tuple[str, bool]:
    """The commit, and whether src/, benchmarks/ or configs/ have uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "benchmarks", "configs"],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return sha, bool(dirty)


def flatten(d: dict, prefix: str = "") -> dict:
    """{"a": {"b": 1}} → {"a.b": 1}, for MLflow parameters."""
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = str(value)[:500]
    return out


@contextlib.contextmanager
def experimentrun(
    experiment: str,
    run: str,
    exp: dict,
    cfg: dict | None = None,
    allow_dirty: bool = False,
    nested: bool = False,
    **tags,
):
    """Start an MLflow run with everything needed to find it again and repeat it."""
    check_experiment(exp, experiment)
    sha, dirty = code_status()
    if dirty and not allow_dirty:
        raise SystemExit(
            "Uncommitted changes in src/, benchmarks/ or configs/. Commit first, so the run"
            " refers to code that exists (or pass allow_dirty=True for a trial)."
        )
    mf = mlflow()
    if mf.get_experiment_by_name(experiment) is None:
        ARTIFACTS.mkdir(exist_ok=True)
        mf.create_experiment(experiment, artifact_location=(ARTIFACTS / experiment).as_uri())
    mf.set_experiment(experiment)
    with mf.start_run(run_name=run, nested=nested) as active:
        mf.set_tags(
            {
                "commit": sha,
                "dirty": str(dirty),
                "hypothesis": str(exp["hypothesis"])[:5000],
                "decision_rule": str(exp["decision_rule"])[:5000],
                "baseline": str(exp["baseline"]),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
                **{f"version.{k}": v for k, v in versions().items()},
                **{k: str(v) for k, v in tags.items()},
            }
        )
        mf.log_dict(exp, "experiment.yaml")
        if cfg is not None:
            data = Path(cfg["data"]["path"])
            if data.exists():
                mf.set_tag("data_sha256", file_hash(data))
            mf.log_params(flatten(json.loads(json.dumps(cfg, default=str))))
            mf.log_dict(json.loads(json.dumps(cfg, default=str)), "config.yaml")
        yield active


def log_table(df: pd.DataFrame, name: str) -> None:
    """A table as a CSV artifact of the active run."""
    mf = mlflow()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        df.to_csv(path, index=False)
        mf.log_artifact(str(path))


def log_figure(fig, name: str) -> None:
    """A figure as an artifact of the active MLflow run."""
    mlflow().log_figure(fig, name)


def log_metrics(metrics: dict[str, float]) -> None:
    """Only finite numbers: MLflow accepts NaN, but an empty value says nothing."""
    clean_df = {}
    for k, v in metrics.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f == f:  # not NaN
            clean_df[k] = f
    mlflow().log_metrics(clean_df)


def export(path: Path = EXPORT) -> pd.DataFrame:
    """All runs of all experiments to one CSV: parameters are left out, tags are not."""
    mf = mlflow()
    experiments = [e.experiment_id for e in mf.search_experiments()]
    runs = mf.search_runs(experiment_ids=experiments, output_format="pandas")
    if runs.empty:
        return runs
    names = {e.experiment_id: e.name for e in mf.search_experiments()}
    runs.insert(0, "experiment", runs["experiment_id"].map(names))
    columns = [
        k
        for k in runs.columns
        if k.startswith(("metrics.", "tags.")) or k in ("experiment", "run_id", "start_time")
    ]
    columns = [k for k in columns if not k.startswith("tags.mlflow.log-model")]
    out = runs[columns].sort_values(["experiment", "start_time"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        set_up_logging(load_config(), "tracking")
        logger.info("%d runs to %s", len(export()), EXPORT)
    else:
        raise SystemExit("python -m src.serving.tracking export")
