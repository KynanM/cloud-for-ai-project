"""How solid are the conclusions? Risk per hotel, dependent nights, blocks of time.

python -m src.research.robustness <task>, with as task:

risk              too many per hotel × month, with intervals: an average hides outliers bootstrap
block bootstrap against separate nights: consecutive nights are related rolling           rolling
origin with an embargo: does the model choice hold over the seasons? complexity        complexity
ladder against the latency limit: is a larger model worth it? weighting         weighting with and
without recalibration: does more weight on cancellations help? features          conservative
feature set: without each column that may be filled in later calibration       calibration per bin,
with counts and intervals: are the probabilities right? claims            contract A/B and
duplicates in the split: the figures behind two claims in the text confidence_hotel  a certainty per
hotel instead of 0.80 for both everything        all tasks above

Every experiment has a description recorded in advance in configs/experiments/ and an MLflow run per
variant (src/serving/tracking.py). Output in results/audit/ and results/figures/.

The choice is made on the validation or on the rolling origin folds, never on the test. The test
only appears in `risk` (diagnosis, marked), and that needs `test_toegestaan` (test allowed).
"""

import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.frozen import FrozenEstimator  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit, train_test_split  # noqa: E402

from ..config import load_config  # noqa: E402
from ..data import arrival_date, clean, load_data, stop_on_error  # noqa: E402
from ..evaluate import confidences_profit_curve, with_variant  # noqa: E402
from ..figures import (  # noqa: E402
    draw_bootstrap,
    draw_calibration_table,
    draw_complexity,
    draw_risk,
    draw_rolling,
)
from ..folds import folds  # noqa: E402
from ..gates import slo_p95_ms  # noqa: E402
from ..logbook import set_up_logging  # noqa: E402
from ..nights import (  # noqa: E402
    assess,
    capacity,
    dispersion_factor,
)
from ..predict import run_job  # noqa: E402
from ..probabilities import predict_probabilities  # noqa: E402
from ..serving.tracking import (  # noqa: E402
    experimentrun,
    load_experiment,
    log_figure,
    log_metrics,
    log_table,
)
from ..train import build_pipeline, complete_nights, features_and_label  # noqa: E402
from .audit import booking_nights  # noqa: E402
from .experiments import CHOSEN, Setup, bootstrap, both, model_comparison, variant  # noqa: E402

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

LEVEL = 0.90


# --------------------------------------------------------------------------- statistics


def wilson(k: int, n: int, level: float = LEVEL) -> tuple[float, float]:
    """Wilson interval for a share. Assumes independent nights: optimistic."""
    if n == 0:
        return np.nan, np.nan
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=level, method="wilson")
    return float(ci.low), float(ci.high)


def block_bootstrap(
    table: pd.DataFrame,
    value: str,
    block_length: int,
    seed: int,
    repetitions: int = 2000,
    level: float = LEVEL,
) -> tuple[float, float]:
    """Interval for the mean of `value` per hotel night, with blocks of calendar days.

    Circular moving-block bootstrap: draw blocks of `block_length` consecutive dates until the
    series is as long as the original. Both hotels of the same date stay together (paired). Nights
    that overlap (long stays, groups, season) then stay together; drawing separate nights as if they
    were independent gives an interval that is too narrow.
    """
    per_date = table.groupby("night")[value].agg(["sum", "count"]).sort_index()
    totals, number = per_date["sum"].to_numpy(), per_date["count"].to_numpy()
    n = len(totals)
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(repetitions, blocks))
    idx = ((starts[:, :, None] + np.arange(block_length)) % n).reshape(repetitions, -1)[:, :n]
    means = totals[idx].sum(axis=1) / number[idx].sum(axis=1)
    alfa = (1 - level) / 2
    return float(np.quantile(means, alfa)), float(np.quantile(means, 1 - alfa))


def error_per_night(nights: pd.DataFrame) -> pd.Series:
    """|expected − real| per hotel night: what the block bootstrap compares between two variants."""
    return nights.set_index(["hotel", "night"]).eval("abs(expected - actual)")


def difference_table(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """Per hotel night: b − a, with the night as a column (for the block bootstrap)."""
    d = (b - a).dropna().rename("difference").reset_index()
    return d


def write(table: pd.DataFrame, file: str) -> Path:
    """Write a table to results/audit/ and show it in the log."""
    cfg = load_config()
    path = cfg["results"] / "audit" / file
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.4f")
    logger.info("%s\n%s", file, table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return path


def figure_path(name: str) -> Path:
    """The path of a figure in results/figures/; the folder is made if it does not exist."""
    path = load_config()["results"] / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def on_validation(o: Setup, cfg: dict) -> dict:
    """Learn on the training and measure on the validation: the standard run of the experiments
    here.
    """
    return o.run(cfg, "validation", "training", "validation")


def with_delta(
    table: pd.DataFrame, column: str, errors: dict, reference: str, seed: int
) -> pd.DataFrame:
    """Per row the difference in MAE per night with `reference`, with a block bootstrap of
    7 days.
    """
    for i, row in table.iterrows():
        d = difference_table(errors[reference], errors[row[column]])
        table.loc[i, "delta_mae"] = d["difference"].mean()
        table.loc[i, "delta_block7_low"], table.loc[i, "delta_block7_high"] = block_bootstrap(
            d, "difference", 7, seed
        )
    return table


def log_per_row(
    experiment: str,
    table: pd.DataFrame,
    column: str,
    exp: dict,
    cfg: dict,
    metrics: dict,
    tables: list,
    figure: tuple | None = None,
    **tags,
) -> None:
    """One MLflow run per row: the metrics (name → column), the tables and optionally a figure."""
    for _, row in table.iterrows():
        with experimentrun(experiment, row[column], exp, cfg, **tags):
            log_metrics({name: row[k] for name, k in metrics.items()})
            for t, name in tables:
                log_table(t, name)
            if figure is not None:
                log_figure(*figure)


# --------------------------------------------------------------------------- risk


def risk_per_group(saved: dict, o: Setup) -> pd.DataFrame:
    """Too many per model × period × hotel × month, with three denominators and two intervals."""
    rows = []
    for (kind, country, period), b in saved.items():
        if country:
            continue
        _, n = assess(b["nights"], b["factor"], o.cap, o.occupied, b["cfg"], detail=True)
        n = n.assign(month=pd.to_datetime(n["night"]).dt.strftime("%Y-%m"))
        n["too_many_night"] = (n["actual"] < n["k"]).astype(float)
        n["shortfall"] = np.maximum(n["k"] - n["actual"], 0)
        for (hotel, month), g in n.groupby(["hotel", "month"]):
            k_too_many = int(g["too_many_night"].sum())
            low, high = wilson(k_too_many, len(g))
            lower_bound, upper_bound = (
                block_bootstrap(g, "too_many_night", 7, o.cfg["model"]["seed"])
                if len(g) >= 7
                else (np.nan, np.nan)
            )
            full, kpos = g[g["full"]], g[g["k"] > 0]
            rows.append(
                {
                    "model": kind,
                    "period": period,
                    "rol": "choice" if period == "validation" else "alleen diagnose",
                    "hotel": hotel,
                    "month": month,
                    "nights": len(g),
                    "too_many": g["too_many_night"].mean(),
                    "wilson_low": low,
                    "wilson_high": high,
                    "block7_low": lower_bound,
                    "block7_high": upper_bound,
                    "full_nights": len(full),
                    "too_many_full": full["too_many_night"].mean() if len(full) else np.nan,
                    "nights_k_pos": len(kpos),
                    "too_many_k_pos": kpos["too_many_night"].mean() if len(kpos) else np.nan,
                    "shortfall_mean": g["shortfall"].mean(),
                    "shortfall_p95": g["shortfall"].quantile(0.95),
                    "shortfall_max": g["shortfall"].max(),
                    "above_limit": g["too_many_night"].mean() > o.cfg["advice"]["risk_limit"],
                }
            )
    return pd.DataFrame(rows)


def risk(o: Setup) -> pd.DataFrame:
    """E3: the share of nights with too many rooms per hotel and month, with intervals."""
    exp = load_experiment("e3_risk")
    _, saved = model_comparison(o)
    table = risk_per_group(saved, o)
    path = write(table, "risk_per_group.csv")
    fig = draw_risk(table, o.cfg["advice"]["risk_limit"], figure_path("risk_per_month.png"))
    for model, g in table.groupby("model"):
        with experimentrun("e3_risk", model, exp, o.cfg):
            val, test = g[g["period"] == "validation"], g[g["period"] == "test"]
            log_metrics(
                {
                    "policy.groups_above_limit_validation": val["above_limit"].sum(),
                    "policy.groups_above_limit_test": test["above_limit"].sum(),
                    "policy.max_too_many_validation": val["too_many"].max(),
                    "policy.max_too_many_test": test["too_many"].max(),
                }
            )
            log_table(g, path.name)
            log_figure(fig, "risk_per_month.png")
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- bootstrap


def provable(low: float, high: float) -> bool:
    """An interval that does not contain 0: both limits have the same sign."""
    return np.sign(low) == np.sign(high)


def bootstrap_row(name: str, unit: str, a: pd.Series, b: pd.Series, seed: int) -> dict:
    """The difference b − a per night, with an interval over separate nights and over blocks of
    days.
    """
    d = difference_table(a, b)
    low0, high0 = bootstrap(d["difference"], seed)
    row = {
        "comparison": name,
        "unit": unit,
        "nights": len(d),
        "difference": d["difference"].mean(),
        "single_nights_low": low0,
        "single_nights_high": high0,
    }
    for length in (1, 7, 14, 28):
        low, high = block_bootstrap(d, "difference", length, seed)
        row[f"block{length}_low"], row[f"block{length}_high"] = low, high
    row["conclusion_single_nights"] = "provable" if provable(low0, high0) else "niet aantoonbaar"
    row["conclusion_block7_and_14"] = (
        "provable"
        if provable(row["block7_low"], row["block7_high"])
        and provable(row["block14_low"], row["block14_high"])
        else "niet aantoonbaar"
    )
    row["stays_stand"] = row["conclusion_single_nights"] == row["conclusion_block7_and_14"]
    return row


def euro_full_nights(nights, factor, o: Setup, cfg: dict, confidence: float) -> pd.Series:
    """Euros per fully booked hotel night at a given certainty."""
    _, n = assess(nights, factor, o.cap, o.occupied, cfg, confidence, detail=True)
    return n[n["full"]].set_index(["hotel", "night"])["euro"]


def bootstrap_sensitivity(o: Setup) -> pd.DataFrame:
    """E4: do the conclusions over separate nights hold if nights stay together in blocks?"""
    exp = load_experiment("e4_bootstrap")
    seed = o.cfg["model"]["seed"]
    basis = with_variant(o.cfg, *CHOSEN)
    r = {
        "boosting": on_validation(o, basis),
        "boosting 200": on_validation(
            o, variant(basis, model__boosting={**basis["model"]["boosting"], "max_iter": 200})
        ),
        "logreg": on_validation(o, with_variant(o.cfg, "logreg", False)),
        "rule_of_thumb": on_validation(o, with_variant(o.cfg, "rule_of_thumb", False)),
    }
    error = {k: error_per_night(v["nights"]) for k, v in r.items()}
    nights = r["boosting"]["nights"]
    factor = dispersion_factor(nights)
    comparisons = [
        ("200 tegenover 100 iteraties", "Δ MAE", error["boosting"], error["boosting 200"]),
        ("logreg tegenover boosting", "Δ MAE", error["boosting"], error["logreg"]),
        ("vuistregel tegenover boosting", "Δ MAE", error["boosting"], error["rule_of_thumb"]),
        (
            "zekerheid 0,725 tegenover 0,80",
            "Δ € per volle nacht",
            euro_full_nights(nights, factor, o, basis, 0.80),
            euro_full_nights(nights, factor, o, basis, 0.725),
        ),
    ]
    table = pd.DataFrame([bootstrap_row(*v, seed) for v in comparisons])
    path = write(table, "bootstrap_sensitivity.csv")
    fig = draw_bootstrap(table, figure_path("bootstrap_block_length.png"))
    for _, row in table.iterrows():
        with experimentrun("e4_bootstrap", row["comparison"], exp, o.cfg):
            log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float, np.floating))})
            log_table(table, path.name)
    log_single_figure(fig, "e4_bootstrap", exp, o.cfg, "bootstrap_block_length.png")
    plt.close(fig)
    return table


def log_single_figure(fig, experiment: str, exp: dict, cfg: dict, name: str) -> None:
    """A figure in its own run "figuur", for experiments with one run per variant."""
    with experimentrun(experiment, "figure", exp, cfg):
        log_figure(fig, name)


# --------------------------------------------------------------------------- rolling


def measure_fold(model, fold, o: Setup, cfg: dict, factor: dict | None) -> tuple:
    """Predict an evaluation block, count per hotel night (only complete nights), assess."""
    y = fold.measure[cfg["target"]]
    p = predict_probabilities(model, fold.measure, cfg)
    nights = complete_nights(fold.measure, p, fold.begin, fold.end, cfg, o.df)
    own = dispersion_factor(nights)
    used = factor if factor is not None else own
    cap = capacity(o.occupied, fold.train_end, cfg["advice"]["capacity_percentile"])
    table = assess(nights, used, cap, o.occupied, cfg)
    return table, own, y.to_numpy(), p, nights


def rolling_row(kind: str, fold, row: pd.Series, y, p, fit_time: float, previous) -> dict:
    """One row of the rolling origin: model × quarter × hotel, with error, risk and calibration."""
    hotel = row["hotel"]
    mask = np.ones(len(y), bool) if hotel == "both" else (fold.measure["hotel"] == hotel).to_numpy()
    return {
        "model": kind,
        "fold": fold.name,
        "train_end": f"{fold.train_end:%Y-%m-%d}",
        "train_bookings": len(fold.train),
        "hotel": hotel,
        "nights": row["nights"],
        "mae": row["mae"],
        "bias": row["bias"],
        "predicted_actual": row["predicted_actual"],
        "too_many": row["too_many"],
        "euro_per_full_night": row["euro_per_full_night"],
        "full_nights": row["full_nights"],
        "auc": roc_auc_score(y[mask], p[mask]),
        "brier": brier_score_loss(y[mask], p[mask]),
        "logloss": log_loss(y[mask], np.clip(p[mask], 1e-6, 1 - 1e-6)),
        "factor": "vorige fold" if previous is not None else "eigen fold (eerste)",
        "fit_time_s": fit_time,
    }


def rolling_folds(o: Setup) -> tuple[pd.DataFrame, dict]:
    """Per model and quarter: learn on everything before the embargo, measure on the quarter.

    The spread factor comes from the previous quarter, as it would in practice.
    """
    rows, errors = [], {}
    for kind in ["rule_of_thumb", "logreg", "boosting"]:
        cfg = with_variant(o.cfg, kind, False)
        previous = None
        for fold in folds(o.df, o.cfg):
            start = time.perf_counter()
            model = build_pipeline(cfg).fit(*features_and_label(fold.train, cfg))
            fit_time = time.perf_counter() - start
            table, own, y, p, nights = measure_fold(model, fold, o, cfg, previous)
            errors[(kind, fold.name)] = error_per_night(nights)
            for _, row in table.iterrows():
                rows.append(rolling_row(kind, fold, row, y, p, fit_time, previous))
            previous = own
    return pd.DataFrame(rows), errors


def rolling_decision(table: pd.DataFrame, errors: dict, o: Setup) -> pd.DataFrame:
    """Does boosting stay? Lowest mean MAE, better than logreg in 3 of 4 quarters, within the risk
    limit per hotel. Plus the difference with logreg over all folds, with a block bootstrap.
    """
    both_ = table[table["hotel"] == "both"]
    rank = both_.pivot(index="fold", columns="model", values="mae")
    profit_vs_logreg = int((rank["boosting"] < rank["logreg"]).sum())
    mean = rank.mean()
    over_limit = table[
        (table["model"] == "boosting")
        & (table["hotel"] != "both")
        & (table["too_many"] > o.cfg["advice"]["risk_limit"])
    ]
    stays = bool(mean.idxmin() == "boosting" and profit_vs_logreg >= 3 and over_limit.empty)
    table["decision"] = "boosting blijft" if stays else "keuze heroverwegen"
    a = pd.concat([errors[("boosting", f.name)] for f in folds(o.df, o.cfg)])
    b = pd.concat([errors[("logreg", f.name)] for f in folds(o.df, o.cfg)])
    d = difference_table(a, b)
    low, high = block_bootstrap(d, "difference", 7, o.cfg["model"]["seed"])
    table["delta_mae_logreg_min_boosting"] = d["difference"].mean()
    table["delta_block7_low"], table["delta_block7_high"] = low, high
    return table


def rolling_origin(o: Setup) -> pd.DataFrame:
    """E5: is boosting still the best choice over four quarters (rolling origin, with an
    embargo)?
    """
    exp = load_experiment("e5_rolling")
    table, errors = rolling_folds(o)
    table = rolling_decision(table, errors, o)
    path = write(table, "rolling_origin.csv")
    fig = draw_rolling(table, figure_path("rolling_origin_mae.png"))
    for kind, g in table.groupby("model"):
        with experimentrun(
            "e5_rolling",
            kind,
            exp,
            with_variant(o.cfg, kind, False),
            decision=table["decision"].iloc[0],
        ):
            bb = g[g["hotel"] == "both"]
            log_metrics(
                {
                    "ml.mae_mean_folds": bb["mae"].mean(),
                    "ml.mae_sd_folds": bb["mae"].std(),
                    "ml.auc_mean_folds": bb["auc"].mean(),
                    "policy.max_too_many_per_hotel": g[g["hotel"] != "both"]["too_many"].max(),
                    "business.euro_mean_folds": bb["euro_per_full_night"].mean(),
                    "software.fit_time_s": bb["fit_time_s"].mean(),
                }
            )
            log_table(g, path.name)
            log_figure(fig, "rolling_origin_mae.png")
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- complexity


def core_latency(model, cfg: dict, factor: dict, cap: dict, repetitions: int = 50) -> dict:
    """p50/p95 of run_job() on the normal workload (results/software/workloads.json)."""
    workload_file = json.loads(
        (cfg["results"] / "software" / "workloads.json").read_text(encoding="utf-8")
    )
    normal = workload_file["workloads"]["normal"]
    df = pd.read_csv(Path(cfg["results"]).parent / normal["file"])
    night = pd.Timestamp(normal["night"])
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    settings = {"factor": factor, "capacity": cap}
    for _ in range(5):
        run_job(df.copy(), model, settings, cfg, night, as_of=as_of)
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        run_job(df.copy(), model, settings, cfg, night, as_of=as_of)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def model_kb(model, cfg: dict) -> float:
    """The size of the model file in KB, compressed as src.train saves it."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.joblib"
        joblib.dump(model, path, compress=cfg["model"]["compress"])
        return path.stat().st_size / 1024


STEPS = [
    ("0 vuistregel", "rule_of_thumb", {}),
    ("1 logreg", "logreg", {}),
    ("2 boosting 50 it, 7 bladeren", "boosting", {"max_iter": 50, "max_leaf_nodes": 7}),
    (
        "3 boosting 100 it, 7 bladeren, 300/blad",
        "boosting",
        {"max_leaf_nodes": 7, "min_samples_leaf": 300},
    ),
    ("4 boosting huidig", "boosting", {}),
    ("5 boosting 200 it", "boosting", {"max_iter": 200}),
    (
        "6 boosting 400 it, lr 0,025, 31 bladeren",
        "boosting",
        {"max_iter": 400, "learning_rate": 0.025, "max_leaf_nodes": 31},
    ),
    (
        "7 boosting 1000 it, lr 0,01, 63 bladeren, 20/blad",
        "boosting",
        {"max_iter": 1000, "learning_rate": 0.01, "max_leaf_nodes": 63, "min_samples_leaf": 20},
    ),
    ("8 random forest, 300 bomen", "randomforest", {}),
]


def step_config(o: Setup, kind: str, change: dict) -> dict:
    """The config of one step: a model, for boosting with other hyperparameters."""
    cfg = with_variant(o.cfg, kind if kind != "randomforest" else "boosting", False)
    cfg["model"]["kind"] = kind
    if kind == "boosting":
        cfg["model"]["boosting"] = {**cfg["model"]["boosting"], **change}
    return cfg


def measure_step(o: Setup, name: str, kind: str, change: dict) -> tuple[dict, pd.Series]:
    """One step on the validation: error, risk and euros, plus latency and size of the model."""
    cfg = step_config(o, kind, change)
    start = time.perf_counter()
    r = on_validation(o, cfg)
    factor = dispersion_factor(r["nights"])
    per_hotel = assess(r["nights"], factor, o.cap, o.occupied, cfg)
    model = build_pipeline(cfg).fit(*features_and_label(o.parts["training"], cfg))
    latency = core_latency(model, cfg, factor, o.cap)
    t = both(per_hotel)
    h = per_hotel.set_index("hotel")
    row = {
        "step": name,
        "kind": kind,
        "mae": t["mae"],
        "bias": t["bias"],
        "auc": roc_auc_score(r["y"], r["p"]),
        "brier": brier_score_loss(r["y"], r["p"]),
        "too_many_city": h.loc["City Hotel", "too_many"],
        "too_many_resort": h.loc["Resort Hotel", "too_many"],
        "euro_per_full_night": t["euro_per_full_night"],
        "core_p50_ms": latency["p50_ms"],
        "core_p95_ms": latency["p95_ms"],
        "model_kb": model_kb(model, cfg),
        "fit_time_s": r["fit_time_s"],
        "duration_s": time.perf_counter() - start,
    }
    logger.info("step %s: MAE %.3f, p95 %.0f ms", name, t["mae"], latency["p95_ms"])
    return row, error_per_night(r["nights"])


def choose_step(table: pd.DataFrame, limit_ms: float, limit: float) -> tuple[pd.DataFrame, str]:
    """Within the limits (latency, risk per hotel) and demonstrably better than the current step:
    the lowest MAE. Otherwise the current one stays.
    """
    table["within_limits"] = (
        (table["core_p95_ms"] <= limit_ms)
        & (table["too_many_city"] <= limit)
        & (table["too_many_resort"] <= limit)
    )
    table["provable_better_dan_current"] = table["delta_block7_high"] < 0
    candidates = table[table["within_limits"] & table["provable_better_dan_current"]]
    chosen = (
        candidates.sort_values("mae").iloc[0]["step"] if len(candidates) else "4 boosting huidig"
    )
    table["chosen"] = table["step"] == chosen
    table["bindt_de_latency_limit"] = bool((table["core_p95_ms"] > limit_ms).any())
    return table, chosen


def complexity_ladder(o: Setup) -> pd.DataFrame:
    """E6 (lesson 06 p. 23): from rule of thumb to random forest, the MAE against the
    latency limit.
    """
    exp = load_experiment("e6_complexity")
    limit_ms = slo_p95_ms()
    rows, errors = [], {}
    for name, kind, change in STEPS:
        row, errors[name] = measure_step(o, name, kind, change)
        rows.append(row)
    seed = o.cfg["model"]["seed"]
    table = with_delta(pd.DataFrame(rows), "step", errors, "4 boosting huidig", seed)
    table, chosen = choose_step(table, limit_ms, o.cfg["advice"]["risk_limit"])
    path = write(table, "complexity.csv")
    fig = draw_complexity(table, limit_ms, figure_path("complexity.png"))
    metrics = {
        "ml.mae": "mae",
        "ml.auc": "auc",
        "policy.too_many_city": "too_many_city",
        "policy.too_many_resort": "too_many_resort",
        "software.core_p95_ms": "core_p95_ms",
        "software.model_kb": "model_kb",
        "software.fit_time_s": "fit_time_s",
        "business.euro_per_full_night": "euro_per_full_night",
    }
    tables, figure = [(table, path.name)], (fig, "complexity.png")
    log_per_row("e6_complexity", table, "step", exp, o.cfg, metrics, tables, figure, chosen=chosen)
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- weighting


def weighting_variants(basis: dict) -> list[tuple[str, dict, bool]]:
    """Reference and weighted classes, each without and with isotonic recalibration."""
    weighted = {**basis["model"]["boosting"], "class_weight": "balanced"}
    return [
        ("reference", basis, False),
        ("referentie + isotoon", basis, True),
        ("balanced", variant(basis, model__boosting=weighted), False),
        ("balanced + isotoon", variant(basis, model__boosting=weighted), True),
    ]


def learn_variant(cfg: dict, recalibrate: bool, training, early, late):
    """Learn on the training; with recalibration, the model learns on `early` and the isotonic
    recalibration on the last two months, so that the recalibration learns on unseen data.
    """
    if not recalibrate:
        return build_pipeline(cfg).fit(*features_and_label(training, cfg))
    model = build_pipeline(cfg).fit(*features_and_label(early, cfg))
    return CalibratedClassifierCV(FrozenEstimator(model), method="isotonic").fit(
        *features_and_label(late, cfg)
    )


def measure_weighting(o: Setup, name: str, cfg: dict, model, basis: dict) -> tuple[dict, pd.Series]:
    """One variant on the validation: error, risk, euros, calibration and latency."""
    measure, g = o.parts["validation"], o.g
    y_measure = measure[basis["target"]]
    p = predict_probabilities(model, measure, basis)
    nights = complete_nights(measure, p, g["validation_start"], g["validation_end"], cfg, o.df)
    factor = dispersion_factor(nights)
    t = both(assess(nights, factor, o.cap, o.occupied, cfg))
    row = {
        "variant": name,
        "mae": t["mae"],
        "bias": t["bias"],
        "predicted_actual": t["predicted_actual"],
        "too_many": t["too_many"],
        "euro_per_full_night": t["euro_per_full_night"],
        "walked": t["walked"],
        "auc": roc_auc_score(y_measure, p),
        "brier": brier_score_loss(y_measure, p),
        "logloss": log_loss(y_measure, np.clip(p, 1e-6, 1 - 1e-6)),
        "core_p95_ms": core_latency(model, cfg, factor, o.cap, repetitions=30)["p95_ms"],
    }
    return row, error_per_night(nights)


def weighting(o: Setup) -> pd.DataFrame:
    """E6b: reference, isotonic recalibration, weighted classes, and weighted classes recalibrated.

    Recalibration on a part that is separate in time: the last two months before the end of the
    training. The model learns on the rest; the recalibration only learns on those two months.
    """
    exp = load_experiment("e6b_weighting")
    basis = with_variant(o.cfg, *CHOSEN)
    training = o.parts["training"]
    arrival = arrival_date(training)
    limit = arrival.max() - pd.DateOffset(months=2)
    early, late = training[arrival <= limit], training[arrival > limit]
    rows, errors = [], {}
    for name, cfg, recalibrate in weighting_variants(basis):
        model = learn_variant(cfg, recalibrate, training, early, late)
        row, errors[name] = measure_weighting(o, name, cfg, model, basis)
        rows.append(row)
    table = with_delta(pd.DataFrame(rows), "variant", errors, "reference", o.cfg["model"]["seed"])
    table["provable_better"] = table["delta_block7_high"] < 0
    path = write(table, "weighting.csv")
    metrics = {
        "ml.mae": "mae",
        "ml.predicted_actual": "predicted_actual",
        "ml.brier": "brier",
        "business.euro_per_full_night": "euro_per_full_night",
        "software.core_p95_ms": "core_p95_ms",
    }
    log_per_row("e6b_weighting", table, "variant", exp, o.cfg, metrics, [(table, path.name)])
    return table


# --------------------------------------------------------------------------- features

FEATURESETS = {
    "S0 huidig": [],
    "S1 conservatief": [
        "adults",
        "children",
        "babies",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "meal",
        "reserved_room_type",
        "customer_type",
    ],
    "S2a zonder previous_*": ["previous_cancellations", "previous_bookings_not_canceled"],
    "S2b zonder verblijfsduur als feature": ["stays_in_weekend_nights", "stays_in_week_nights"],
    "S2c zonder customer_type": ["customer_type"],
    "S2d zonder adr": ["adr"],
}


def measure_featureset(o: Setup, basis: dict, name: str, away: list) -> tuple[dict, pd.Series]:
    """One feature set on the validation: without the columns in `away`."""
    cfg = variant(
        basis,
        features__numeric=[k for k in basis["features"]["numeric"] if k not in away],
        features__categorical=[k for k in basis["features"]["categorical"] if k not in away],
    )
    r = on_validation(o, cfg)
    factor = dispersion_factor(r["nights"])
    t = both(assess(r["nights"], factor, o.cap, o.occupied, cfg))
    model = build_pipeline(cfg).fit(*features_and_label(o.parts["training"], cfg))
    row = {
        "featureset": name,
        "omitted": ", ".join(away) or "—",
        "mae": t["mae"],
        "bias": t["bias"],
        "too_many": t["too_many"],
        "euro_per_full_night": t["euro_per_full_night"],
        "auc": roc_auc_score(r["y"], r["p"]),
        "brier": brier_score_loss(r["y"], r["p"]),
        "core_p95_ms": core_latency(model, cfg, factor, o.cap, repetitions=30)["p95_ms"],
    }
    return row, error_per_night(r["nights"])


def featuresets(o: Setup) -> pd.DataFrame:
    """E7: does a more conservative feature set cost anything? Every set against the current one
    (S0).
    """
    exp = load_experiment("e7_features")
    basis = with_variant(o.cfg, *CHOSEN)
    rows, errors = [], {}
    for name, away in FEATURESETS.items():
        row, errors[name] = measure_featureset(o, basis, name, away)
        rows.append(row)
    table = with_delta(
        pd.DataFrame(rows), "featureset", errors, "S0 huidig", o.cfg["model"]["seed"]
    )
    table["within_interval_from_s0"] = (table["delta_block7_low"] <= 0) & (
        table["delta_block7_high"] >= 0
    )
    path = write(table, "features.csv")
    metrics = {
        "ml.mae": "mae",
        "ml.auc": "auc",
        "policy.too_many": "too_many",
        "business.euro_per_full_night": "euro_per_full_night",
        "software.core_p95_ms": "core_p95_ms",
    }
    log_per_row("e7_features", table, "featureset", exp, o.cfg, metrics, [(table, path.name)])
    return table


# --------------------------------------------------------------------------- calibration


def calibration_bins(y: np.ndarray, p: np.ndarray) -> tuple[list[dict], float]:
    """Ten quantile bins of the probability: per bin the mean probability, the share and a 95 %
    Wilson interval, plus the ECE (the weighted difference between probability and share).
    """
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bin_ = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    bins, ece = [], 0.0
    for b in np.unique(bin_):
        m = bin_ == b
        k, n = int(y[m].sum()), int(m.sum())
        wl, wh = wilson(k, n, 0.95)
        ece += n / len(y) * abs(p[m].mean() - y[m].mean())
        bins.append(
            {
                "bin": int(b),
                "n": n,
                "mean_probability": p[m].mean(),
                "share": y[m].mean(),
                "wilson95_low": wl,
                "wilson95_high": wh,
            }
        )
    return bins, ece


def calibration(o: Setup) -> pd.DataFrame:
    """E10: the calibration per hotel on the validation, per bin with counts and intervals."""
    exp = load_experiment("e10_calibration")
    rows = []
    hotels = o.parts["validation"]["hotel"].to_numpy()
    for kind in ["rule_of_thumb", "logreg", "boosting"]:
        r = on_validation(o, with_variant(o.cfg, kind, False))
        for hotel in ["City Hotel", "Resort Hotel"]:
            mask = hotels == hotel
            bins, ece = calibration_bins(r["y"][mask], r["p"][mask])
            rows += [{"model": kind, "hotel": hotel, **b, "ece": ece} for b in bins]
    table = pd.DataFrame(rows)
    fig = draw_calibration_table(table, figure_path("calibration_intervals.png"))
    path = write(table, "calibration.csv")
    for (kind, hotel), g in table.groupby(["model", "hotel"]):
        with experimentrun("e10_calibration", f"{kind} · {hotel}", exp, o.cfg):
            log_metrics({"ml.ece": g["ece"].iloc[0]})
            log_table(g, path.name)
    log_single_figure(fig, "e10_calibration", exp, o.cfg, "calibration_intervals.png")
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- claims


def contract_mae(o: Setup) -> pd.DataFrame:
    """MAE of the same predictions against the label of contract A and of contract B."""
    bn = booking_nights(clean(load_data(o.cfg["data"]["path"]), o.cfg), o.cfg)
    b_per_night = bn[bn["in_b"]].groupby(["hotel", "night"])["label"].sum().rename("actual_b")
    rows = []
    for kind in ["rule_of_thumb", "logreg", "boosting"]:
        r = on_validation(o, with_variant(o.cfg, kind, False))
        n = (
            r["nights"]
            .set_index(["hotel", "night"])
            .join(b_per_night, how="left")
            .fillna({"actual_b": 0})
        )
        rows.append(
            {
                "model": kind,
                "nights": len(n),
                "mae_label_a": (n["expected"] - n["actual"]).abs().mean(),
                "mae_label_b": (n["expected"] - n["actual_b"]).abs().mean(),
                "mean_abs_a_min_b": (n["actual"] - n["actual_b"]).abs().mean(),
            }
        )
    table = pd.DataFrame(rows)
    table["difference_mae_b_min_a"] = table["mae_label_b"] - table["mae_label_a"]
    return table


def duplicates_split(o: Setup) -> pd.DataFrame:
    """Random split with and without exact copies on both sides of the split, next to the time
    split.
    """
    together = pd.concat([o.parts["training"], o.parts["validation"]])
    away = [
        k
        for k in together.columns
        if k.startswith("reservation_status") or k in ("is_canceled", o.cfg["target"])
    ]
    key = pd.util.hash_pandas_object(together.drop(columns=away), index=False)
    seed = o.cfg["model"]["seed"]
    learn, measure = train_test_split(together, test_size=0.2, random_state=seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    i_learn, i_measure = next(gss.split(together, groups=key))
    split = [
        ("random", learn, measure),
        ("willekeurig, kopieën samen", together.iloc[i_learn], together.iloc[i_measure]),
        ("in de tijd", o.parts["training"], o.parts["validation"]),
    ]
    rows = []
    for kind in ["logreg", "boosting"]:
        cfg = with_variant(o.cfg, kind, False)
        for name, a, b in split:
            model = build_pipeline(cfg).fit(*features_and_label(a, cfg))
            rows.append(
                {
                    "model": kind,
                    "split": name,
                    "auc": roc_auc_score(b[cfg["target"]], predict_probabilities(model, b, cfg)),
                    "measure_bookings": len(b),
                }
            )
    table = pd.DataFrame(rows)
    table["share_rows_with_copy"] = float(key.duplicated(keep=False).mean())
    return table


def claims(o: Setup) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E12: two claims measured: the difference between contract A and B, and the copies."""
    exp = load_experiment("e12_claims")
    a, b = contract_mae(o), duplicates_split(o)
    path_a, path_b = write(a, "contract_mae.csv"), write(b, "split_duplicates.csv")
    with experimentrun("e12_claims", "contract en duplicaten", exp, o.cfg):
        row = a[a["model"] == "boosting"].iloc[0]
        log_metrics({"ml.mae_label_a": row["mae_label_a"], "ml.mae_label_b": row["mae_label_b"]})
        log_table(a, path_a.name)
        log_table(b, path_b.name)
    return a, b


# ------------------------------------------------------------------- certainty per hotel


def per_hotel_assessed(nights, factor, cap, occupied, cfg, confidences: dict) -> pd.DataFrame:
    """Assess every hotel with its own certainty; one row per hotel night (detail)."""
    parts = []
    for hotel, z in confidences.items():
        _, n = assess(nights[nights["hotel"] == hotel], factor, cap, occupied, cfg, z, detail=True)
        parts.append(n)
    return pd.concat(parts, ignore_index=True)


def tuning_2016(o: Setup, cfg: dict, confidences) -> pd.DataFrame:
    """Too many and euros per hotel, per certainty, on the folds before the validation (2016)."""
    rows, previous = [], None
    for fold in [f for f in folds(o.df, o.cfg) if f.end < o.g["validation_start"]]:
        model = build_pipeline(cfg).fit(*features_and_label(fold.train, cfg))
        _, own, _, _, nights = measure_fold(model, fold, o, cfg, previous)
        factor = previous if previous is not None else own
        cap = capacity(o.occupied, fold.train_end, cfg["advice"]["capacity_percentile"])
        for z in confidences:
            t = assess(nights, factor, cap, o.occupied, cfg, z)
            for _, r in t[t["hotel"] != "both"].iterrows():
                rows.append(
                    {"fold": fold.name, "confidence": round(float(z), 3), "hotel": r["hotel"],
                     "too_many": r["too_many"], "euro": r["euro_per_full_night"]}
                )  # fmt: skip
        previous = own
    return pd.DataFrame(rows)


def choose_confidence(tuning: pd.DataFrame, limit: float) -> dict:
    """Per hotel the certainty with the most euros for which no fold goes over the risk limit."""
    chosen = {}
    for hotel, g in tuning.groupby("hotel"):
        per_z = g.groupby("confidence").agg(max_too_many=("too_many", "max"), euro=("euro", "mean"))
        within = per_z[per_z["max_too_many"] <= limit]
        chosen[hotel] = float(within["euro"].idxmax()) if len(within) else float(per_z.index.max())
    return chosen


def confidence_variant(name: str, z: dict, r: dict, factor, o: Setup, cfg: dict, limit) -> dict:
    """One variant on the validation: risk per hotel and month, euros and guests moved."""
    n = per_hotel_assessed(r["nights"], factor, o.cap, o.occupied, cfg, z)
    n["month"] = pd.to_datetime(n["night"]).dt.strftime("%Y-%m")
    n["too_many_night"] = (n["actual"] < n["k"]).astype(float)
    month = n.groupby(["hotel", "month"])["too_many_night"].mean()
    full = n[n["full"]]
    return {
        "variant": name,
        "confidence_city": z["City Hotel"],
        "confidence_resort": z["Resort Hotel"],
        "too_many": n["too_many_night"].mean(),
        "max_too_many_hotel_month": month.max(),
        "hotel_month_above_limit": int((month > limit).sum()),
        "euro_per_full_night": full["euro"].mean(),
        "walked": full["walked"].mean(),
        **{f"too_many_{h.split()[0].lower()}_{m}": v for (h, m), v in month.items()},
    }


def confidence_per_hotel(o: Setup) -> pd.DataFrame:
    """A certainty per hotel, tuned on the folds of 2016, measured on Q1 2017."""
    exp = load_experiment("e3b_confidence_hotel")
    cfg = with_variant(o.cfg, *CHOSEN)
    limit = o.cfg["advice"]["risk_limit"]
    tuning = tuning_2016(o, cfg, confidences_profit_curve(o.cfg))
    chosen = choose_confidence(tuning, limit)
    logger.info("Certainty per hotel, tuned on 2016: %s", chosen)

    r = on_validation(o, cfg)
    factor = dispersion_factor(r["nights"])
    variants = [("0,80 voor beide hotels", dict.fromkeys(chosen, cfg["advice"]["confidence"])),
                 ("zekerheid per hotel", chosen)]  # fmt: skip
    table = pd.DataFrame(
        [confidence_variant(name, z, r, factor, o, cfg, limit) for name, z in variants]
    )
    basis, alt = table.iloc[0], table.iloc[1]
    replaces = bool(
        alt["hotel_month_above_limit"] == 0
        and alt["euro_per_full_night"] >= 0.9 * basis["euro_per_full_night"]
    )
    table["decision"] = (
        "zekerheid per hotel" if replaces else "0,80 blijft; risico per maand naar de monitoring"
    )
    path = write(table, "confidence_per_hotel.csv")
    tuning.to_csv(
        path.with_name("confidence_per_hotel_tuning.csv"), index=False, float_format="%.4f"
    )
    metrics = {
        "policy.max_too_many_hotel_month": "max_too_many_hotel_month",
        "policy.hotel_month_above_limit": "hotel_month_above_limit",
        "business.euro_per_full_night": "euro_per_full_night",
        "business.walked": "walked",
    }
    tables = [(table, path.name), (tuning, "confidence_per_hotel_tuning.csv")]
    decision = table["decision"].iloc[0]
    log_per_row(
        "e3b_confidence_hotel", table, "variant", exp, o.cfg, metrics, tables, decision=decision
    )
    return table


# --------------------------------------------------------------------------- main

TASKS = {
    "risk": risk,
    "bootstrap": bootstrap_sensitivity,
    "rolling": rolling_origin,
    "complexity": complexity_ladder,
    "weighting": weighting,
    "features": featuresets,
    "calibration": calibration,
    "claims": claims,
    "confidence_hotel": confidence_per_hotel,
}


@stop_on_error()
def main(argv: list[str]) -> None:
    """python -m src.research.robustness <task|everything>: the chosen robustness experiments."""
    if not argv or any(a not in [*TASKS, "everything"] for a in argv):
        raise SystemExit(
            f"python -m src.research.robustness {{{','.join([*TASKS, 'everything'])}}}"
        )
    cfg = load_config()
    set_up_logging(cfg, "robustness")
    taken = list(TASKS) if "everything" in argv else argv
    # The test only for the diagnosis in `risk`, marked as "alleen diagnose"
    o = Setup(load_data(cfg["data"]["path"]), cfg, test_toegestaan="risk" in taken)
    for task in taken:
        logger.info("=== %s", task)
        TASKS[task](o)


if __name__ == "__main__":
    main(sys.argv[1:])
