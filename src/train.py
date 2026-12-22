"""Train, evaluate and save the model.

python -m src.train
python -m src.train --config path/to/other/config.yaml
"""

import argparse
import json
import logging
import sys
from itertools import pairwise

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from .baseline import RuleOfThumb, make_rule_of_thumb
from .config import PROJECT, input_columns, load_config
from .data import arrival_date, load_data, prepare, stop_on_error
from .features import country_as_group, to_text
from .folds import embargo_end  # one formula for the split and the rolling-origin folds
from .gates import ml_gates, policy_gates, to_dicts
from .logbook import set_up_logging
from .nights import (
    assess,
    capacity,
    coverage,
    dispersion_factor,
    occupancy,
    only_complete,
    per_night,
)
from .probabilities import predict_probabilities
from .serving.manifest import file_hash as manifest_hash
from .serving.release import prepare_serving

# With `python -m` this module is called "__main__". __spec__.name keeps the real name, so the
# log lines always say which module they come from.
logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

# What build_pipeline() returns: a scikit-learn pipeline, or the rule of thumb.
Model = Pipeline | RuleOfThumb


def preprocessing(cfg: dict, numeric, encoder) -> ColumnTransformer:
    """Numeric, categorical and optionally the country. Every column not named here is dropped."""
    steps = [
        ("num", numeric, cfg["features"]["numeric"]),
        (
            "cat",
            Pipeline([("text", FunctionTransformer(to_text)), ("encoder", encoder)]),
            cfg["features"]["categorical"],
        ),
    ]
    if cfg["features"]["use_country"]:
        country = Pipeline(
            [("group", FunctionTransformer(country_as_group)), ("encoder", clone(encoder))]
        )
        steps.append(("country", country, ["country"]))
    return ColumnTransformer(steps)


def logreg(cfg: dict) -> Pipeline:
    """Logistic regression, with imputing and scaling of the numbers and one-hot for the rest."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    encoder = OneHotEncoder(handle_unknown="ignore")
    model = LogisticRegression(**cfg["model"]["logreg"])
    return Pipeline([("preprocessing", preprocessing(cfg, numeric, encoder)), ("model", model)])


def boosting(cfg: dict) -> Pipeline:
    """HistGradientBoostingClassifier, with the categories as categories.

    Trees do not need scaling and handle empty values themselves. A category the model never saw
    becomes empty.
    """
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    n_categorical = len(cfg["features"]["categorical"]) + cfg["features"]["use_country"]
    categorical = [False] * len(cfg["features"]["numeric"]) + [True] * n_categorical
    model = HistGradientBoostingClassifier(
        **cfg["model"]["boosting"],
        categorical_features=categorical,
        # No early stopping: it sets aside a random part of the training set.
        early_stopping=False,
        random_state=cfg["model"]["seed"],
    )
    return Pipeline(
        [("preprocessing", preprocessing(cfg, "passthrough", encoder)), ("model", model)]
    )


def randomforest(cfg: dict) -> Pipeline:
    """Only for the complexity ladder (src.research.robustness). Preprocessing as in boosting.

    scikit-learn forests handle empty values since 1.4.
    """
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    model = RandomForestClassifier(
        **cfg["model"]["randomforest"], random_state=cfg["model"]["seed"], n_jobs=1
    )
    return Pipeline(
        [("preprocessing", preprocessing(cfg, "passthrough", encoder)), ("model", model)]
    )


# Every value of `model.kind`, with the function that builds the model
KINDS = {
    "rule_of_thumb": make_rule_of_thumb,
    "logreg": logreg,
    "boosting": boosting,
    "randomforest": randomforest,
}


def build_pipeline(cfg: dict) -> Model:
    """The model from `model.kind`. Everything that learns from the data is inside the pipeline.

    rule_of_thumb  the baseline: the rate per hotel, segment and lead time (src/baseline.py)
    logreg         logistic regression, with scaling and one-hot
    boosting       HistGradientBoostingClassifier, with the categories as categories
    """
    kind = cfg["model"]["kind"]
    if kind not in KINDS:
        raise ValueError(
            f"Unknown model.kind {kind!r}: choose rule_of_thumb, logreg, boosting or randomforest"
        )
    return KINDS[kind](cfg)


def limits(cfg: dict) -> dict[str, pd.Timestamp]:
    """The dates of the split, with the embargo worked out. Begin and end are inclusive.

    A booking may only be in the training set if its outcome is known at the first decision date
    of the next period. That decision date is `horizon_days` before the first arrival: on
    2 December you decide for 1 January. A no-show is only known the day after the arrival, hence
    the extra day. So training ends on 30-11-2016 and retraining on 28-02-2017.
    """
    s = cfg["split"]
    g = {key: pd.Timestamp(s[key]) for key in s}
    g["training_end"] = embargo_end(g["validation_start"], cfg)
    g["retraining_end"] = embargo_end(g["test_start"], cfg)

    order = ["validation_start", "validation_end", "test_start", "test_end"]
    if any(g[a] >= g[b] for a, b in pairwise(order)):
        raise ValueError(f"The periods in the config are not consecutive: {s}")
    return g


def splits(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Training, validation, retraining and test, on arrival date. Nothing random.

    Retraining overlaps with validation: once the model is chosen, the hotel may use the most
    recent data too. Nothing overlaps with the test set.
    """
    g = limits(cfg)
    arrival = arrival_date(df)
    return {
        "training": df[arrival <= g["training_end"]],
        "validation": df[arrival.between(g["validation_start"], g["validation_end"])],
        "retraining": df[arrival <= g["retraining_end"]],
        "test": df[arrival.between(g["test_start"], g["test_end"])],
    }


def features_and_label(part: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """X and y for scikit-learn: only the input columns from the config, and the label."""
    return part[input_columns(cfg)], part[cfg["target"]]


def fit_and_measure(train_part: pd.DataFrame, measure_part: pd.DataFrame, cfg: dict):
    """Fit on `train_part`, return the model and its AUC on `measure_part`."""
    pipeline = build_pipeline(cfg).fit(*features_and_label(train_part, cfg))
    return pipeline, roc_auc_score(
        measure_part[cfg["target"]], predict_probabilities(pipeline, measure_part, cfg)
    )


def train(df: pd.DataFrame, cfg: dict, parts: dict | None = None) -> tuple[Model, float]:
    """Train on the training set, return the model and the validation AUC. You choose on this.

    `parts`: the result of splits(), if the caller already has it.
    """
    parts = parts or splits(df, cfg)
    return fit_and_measure(parts["training"], parts["validation"], cfg)


def retrain(df: pd.DataFrame, cfg: dict, parts: dict | None = None) -> tuple[Model, float]:
    """Train again on the retraining set and measure once on the test set. Only to report."""
    parts = parts or splits(df, cfg)
    return fit_and_measure(parts["retraining"], parts["test"], cfg)


def nights_from(
    model: Model,
    part: pd.DataFrame,
    begin,
    end,
    cfg: dict,
    all_bookings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predict and count per hotel-night, between begin and end.

    With `all_bookings` (all active bookings) the nights with an incomplete portfolio are left
    out: guests who arrived before `begin` and still stay. See `evaluation.min_coverage` in the
    config and `coverage()` in src/nights.py.
    """
    return complete_nights(
        part, predict_probabilities(model, part, cfg), begin, end, cfg, all_bookings
    )


def complete_nights(
    part: pd.DataFrame,
    probabilities,
    begin,
    end,
    cfg: dict,
    all_bookings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Count probabilities per hotel-night; with `all_bookings` only complete portfolios."""
    nights = per_night(part, probabilities, cfg, begin, end)
    if all_bookings is None:
        return nights
    return only_complete(
        nights, coverage(all_bookings, begin, end), cfg["evaluation"]["min_coverage"]
    )


def mae(nights: pd.DataFrame) -> float:
    """The ML metric: mean |expected - actual number of cancellations| per hotel-night."""
    return float((nights["expected"] - nights["actual"]).abs().mean())


def validate(df: pd.DataFrame, cfg: dict, parts: dict | None = None) -> dict:
    """Everything that is measured on the validation set: the gates and the spread factor.

    auc, mae           of the model, trained on the training set
    mae_rule_of_thumb  of the rule of thumb, on the same nights
    factor             the spread factor per hotel, for the advice k
    """
    parts = parts or splits(df, cfg)
    g = limits(cfg)
    model, auc = train(df, cfg, parts)
    rule_of_thumb = make_rule_of_thumb(cfg).fit(*features_and_label(parts["training"], cfg))
    measure = (parts["validation"], g["validation_start"], g["validation_end"], cfg, df)
    nights = nights_from(model, *measure)
    return {
        "auc": auc,
        "mae": mae(nights),
        "mae_rule_of_thumb": mae(nights_from(rule_of_thumb, *measure)),
        "factor": dispersion_factor(nights),
        "nights": nights,
    }


# A failed gate in plain words. The others get Gate.text().
MESSAGES = {
    "AUC": "AUC {p.value:.3f} is below the minimum {p.limit}",
    "MAE per hotel-night": (
        "MAE {p.value:.2f} is not lower than that of the rule of thumb ({p.limit:.2f})"
    ),
}


def check_gates(items: list, gates: bool) -> None:
    """Log every gate; stop if one fails (unless the gates are skipped)."""
    for gate in items:
        (logger.info if gate.passed else logger.error)("Gate %s", gate.text())
    failed = [p for p in items if not p.passed]
    if failed and gates:
        lines = [MESSAGES.get(p.name, "{t}").format(p=p, t=p.text()) for p in failed]
        message = "Not saved. Failed gate(s):\n  " + "\n  ".join(lines)
        logger.error(message)
        raise SystemExit(message)


def log_parts(df: pd.DataFrame, parts: dict, cfg: dict) -> None:
    """Size, period and base rate of every part in the log, so a shifted split stands out."""
    logger.info(
        "%d bookings active at the decision date, base rate %.1f%%",
        len(df),
        100 * df[cfg["target"]].mean(),
    )
    for name, part in parts.items():
        arrival = arrival_date(part)
        logger.info(
            "  %-12s%7d bookings, arrival %s to %s, base rate %.1f%%",
            name,
            len(part),
            f"{arrival.min():%d-%m-%Y}",
            f"{arrival.max():%d-%m-%Y}",
            100 * part[cfg["target"]].mean(),
        )


def approve_on_validation(
    df: pd.DataFrame, raw: pd.DataFrame, parts: dict, cfg: dict, gates: bool
) -> tuple[dict, dict, pd.DataFrame, list]:
    """Measure on the validation set and stop at a failed ML or policy gate, before retraining.

    Returns the measurements, the capacity per hotel, the assessment per hotel and the gates.
    """
    kind = cfg["model"]["kind"]
    country = ", with country" if cfg["features"]["use_country"] else ", without country"
    logger.info("Model: %s%s", kind, "" if kind == "rule_of_thumb" else country)
    v = validate(df, cfg, parts)
    logger.info(
        "Validation: AUC %.3f, MAE per hotel-night %.2f (rule of thumb %.2f)",
        v["auc"],
        v["mae"],
        v["mae_rule_of_thumb"],
    )
    occupied = occupancy(raw)
    cap = capacity(occupied, limits(cfg)["training_end"], cfg["advice"]["capacity_percentile"])
    per_hotel = assess(v["nights"], v["factor"], cap, occupied, cfg)
    items = ml_gates(v, per_hotel, cfg) + policy_gates(per_hotel, cfg)
    if not gates:
        logger.warning("Gates skipped: only for measurements, never publish this model.")
    check_gates(items, gates)
    return v, cap, per_hotel, items


def advice_settings(run_id: str, v: dict, cap: dict, cfg: dict) -> dict:
    """What the advice k needs besides the model: the spread factor and the capacity."""
    return {
        "run_id": run_id,
        "model": cfg["model"]["kind"],
        "use_country": cfg["features"]["use_country"],
        "factor": v["factor"],
        "capacity": cap,
    }


def save_model(model: Model, manifest: dict, advice: dict, cfg: dict) -> None:
    """Model, advice and manifest to the paths in the config; the manifest ties them with hashes."""
    cfg["model"]["path"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg["model"]["path"], compress=cfg["model"]["compress"])
    cfg["model"]["advice_path"].write_text(json.dumps(advice, indent=2), encoding="utf-8")
    manifest["files"] = {
        "model": manifest_hash(cfg["model"]["path"]),
        "advice": manifest_hash(cfg["model"]["advice_path"]),
    }
    cfg["model"]["manifest_path"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Model saved to %s", cfg["model"]["path"])
    logger.info("Spread factor and capacity saved to %s", cfg["model"]["advice_path"])
    logger.info("Manifest (run %s) saved to %s", manifest["run_id"], cfg["model"]["manifest_path"])


def build_and_save(raw: pd.DataFrame, cfg: dict, gates: bool = True) -> dict:
    """From the raw export to a saved model and advice, if it passes the gates.

    If the model fails one gate (ML, policy or software, see src/gates.py), this stops with
    SystemExit and nothing is saved. Saved: the model, trained again on the retraining set, and
    what the advice k needs (spread factor and capacity per hotel).

    `gates=False` skips the gates, only to measure a model that does not pass them (the rule of
    thumb in the benchmarks); the manifest then says `gates_skipped: true`.

    Part 2: approve_on_validation, retrain and save_model. Part 3 (lessons 06 and 10) is prepared
    in src/serving/release.py: the software gate and the manifest with drift reference and
    thresholds. That step stays in the training: the CI, the API and the drift monitoring use it.
    """
    df = prepare(raw, cfg)
    parts = splits(df, cfg)  # once: every step below uses the same parts
    log_parts(df, parts, cfg)
    v, cap, per_hotel, items = approve_on_validation(df, raw, parts, cfg, gates)

    model, test_auc = retrain(df, cfg, parts)
    logger.info("AUC on the test set, after retraining: %.3f (only reported)", test_auc)
    # Part 3: software gate and manifest (src/serving/release.py); train checks the gates itself
    measured = {"parts": parts, "g": limits(cfg), "v": v, "cap": cap, "items": items}
    measured["gates"] = gates
    manifest, items = prepare_serving(model, df, raw, measured, cfg, check_gates)
    save_model(model, manifest, advice_settings(manifest["run_id"], v, cap, cfg), cfg)
    return {
        **{k: w for k, w in v.items() if k != "nights"},
        "test_auc": test_auc,
        "run_id": manifest["run_id"],
        "gates": to_dicts(items),
        "per_hotel": per_hotel,
    }


@stop_on_error()
def main(argv: list[str]) -> None:
    """python -m src.train: read config and data, train, and save if the gates pass."""
    parser = argparse.ArgumentParser(description="Train model.kind and save it.")
    parser.add_argument("--config", default=PROJECT / "configs" / "default.yaml")
    parser.add_argument(
        "--without-gates", action="store_true", help="only for benchmarks: never publish"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_up_logging(cfg, "train")
    build_and_save(load_data(cfg["data"]["path"]), cfg, gates=not args.without_gates)


if __name__ == "__main__":
    main(sys.argv[1:])
