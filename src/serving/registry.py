"""Compare the three models in MLflow, and register the chosen one with the alias `champion`.

python -m src.train              # first: train and save the chosen model, if it passes the gates
python -m src.serving.registry   # then: one run per model, and the chosen model as a new version
mlflow ui --backend-store-uri sqlite:///mlflow.db

- One run per model (rule of thumb, logreg, boosting) with its settings, MAE and AUC on the
  validation set and the commit. All three are measured in the same way, so MLflow can compare them.
- Only the chosen model goes to the registry. It is the model `src.train` saved, trained again on
  the retraining set, together with its advice settings and manifest.
- The alias `champion` moves to the new version only if every release gate passed. To roll back,
  move the alias to an older version in the MLflow interface.

The live service does not use the registry: Render cannot reach a database on my computer. It trains
the same code again during its build.
"""

import copy
import logging

import pandas as pd

from ..config import input_columns, load_config
from ..data import load_data, prepare, stop_on_error
from ..logbook import set_up_logging
from ..predict import load_model
from ..train import splits, validate
from .manifest import check
from .tracking import code_status, mlflow

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

EXPERIMENT = "model_choice"
NAME = "overbooking"
ALIAS = "champion"
KINDS = ["rule_of_thumb", "logreg", "boosting"]
# MLflow stores a scikit-learn model in a safe format, and wants us to name the parts it does not
# know. These four are inside our own pipeline.
TRUSTED = [
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "src.features.to_text",
]


def log_run(kind: str, df: pd.DataFrame, parts: dict, cfg: dict) -> str:
    """One MLflow run for one model: settings, validation metrics and commit. Returns its id."""
    cfg = copy.deepcopy(cfg)
    cfg["model"]["kind"] = kind
    settings = cfg["rule_of_thumb"] if kind == "rule_of_thumb" else cfg["model"][kind]
    measured = validate(df, cfg, parts)
    commit, dirty = code_status()
    mf = mlflow()
    mf.set_experiment(EXPERIMENT)
    with mf.start_run(run_name=kind) as run:
        mf.log_params({"kind": kind, "use_country": cfg["features"]["use_country"], **settings})
        mf.log_metrics({"validation_mae": measured["mae"], "validation_auc": measured["auc"]})
        mf.set_tags({"commit": commit, "uncommitted_changes": dirty})
    logger.info("%s: MAE %.2f, AUC %.3f", kind, measured["mae"], measured["auc"])
    return run.info.run_id


def register(run_id: str, example: pd.DataFrame, cfg: dict) -> tuple[str, bool]:
    """The saved model as a new version, in the run of its kind. Returns (version, champion)."""
    manifest = check(cfg)
    passed = not manifest.get("gates_skipped") and all(g["passed"] for g in manifest["gates"])
    mf = mlflow()
    with mf.start_run(run_id=run_id):
        info = mf.sklearn.log_model(
            load_model(cfg["model"]["path"]),
            name="model",
            pyfunc_predict_fn="predict_proba",
            input_example=example,
            registered_model_name=NAME,
            skops_trusted_types=TRUSTED,
        )
        mf.log_artifact(str(cfg["model"]["advice_path"]))
        mf.log_artifact(str(cfg["model"]["manifest_path"]))
        mf.log_dict(manifest["gates"], "gates.json")
    version = str(info.registered_model_version)
    if passed:
        mf.MlflowClient().set_registered_model_alias(NAME, ALIAS, version)
    return version, passed


@stop_on_error()
def main() -> None:
    """python -m src.serving.registry: compare the models and register the chosen one."""
    cfg = load_config()
    set_up_logging(cfg, "registry")
    df = prepare(load_data(cfg["data"]["path"]), cfg)
    parts = splits(df, cfg)
    runs = {kind: log_run(kind, df, parts, cfg) for kind in KINDS}
    example = parts["validation"][input_columns(cfg)].head(5)
    version, champion = register(runs[cfg["model"]["kind"]], example, cfg)
    logger.info("%s version %s registered, champion: %s", NAME, version, champion)


if __name__ == "__main__":
    main()
