"""The business metric under other assumptions, and what is left net.

python -m src.research.business scenario   # 108 scenarios with profit_physical()
python -m src.research.business roi        # net value per month, payback time
python -m src.research.business relation   # does a lower MAE go together with more euros?

The euro proxy (`profit()`) is only right if the night is exactly full on the decision date and
every extra room is sold (docs/business_assumptions.md). Here `profit_physical()` varies those
assumptions. It is a scenario analysis, not a reconstruction of what really happened: the data does
not say how many rooms were sold on the decision date.
"""

import itertools
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from ..config import PROJECT, load_config  # noqa: E402
from ..data import load_data, stop_on_error  # noqa: E402
from ..figures import draw_relation, draw_scenario, draw_tornado  # noqa: E402
from ..logbook import set_up_logging  # noqa: E402
from ..nights import profit_physical, with_advice  # noqa: E402
from ..serving.tracking import (  # noqa: E402
    experimentrun,
    load_experiment,
    log_figure,
    log_metrics,
    log_table,
)
from .experiments import Setup, model_comparison  # noqa: E402

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

GRID = {
    "booked_cap": [0.95, 1.00, 1.03],
    "sale_probability": [0.5, 0.8, 1.0],
    "cap_factor": [0.9, 1.0, 1.1],
    "w": [1.5, 2.0, 3.0, 4.0],
}
NAMES = {"rule_of_thumb": "rule_of_thumb", "logreg": "logreg", "boosting": "boosting"}


def nights_with_advice(saved: dict, o: Setup, kind: str, period: str) -> pd.DataFrame:
    """The fully booked hotel nights of a model, with the advice k: where the euros are made."""
    b = saved[(kind, False, period)]
    n = with_advice(b["nights"], b["factor"], o.cap, b["cfg"])
    n = n.merge(o.occupied, on=["hotel", "night"], how="left").fillna({"occupied": 0})
    n["full"] = n["occupied"] >= o.cfg["advice"]["fully_booked_from"] * n["hotel"].map(o.cap)
    return n[n["full"]]


def scenario_euro(n: pd.DataFrame, cap: dict, s: dict, r: float, k=None) -> float:
    """Mean net revenue per full night under scenario `s`, with advice `k` (by default that of the
    model; 0 for the zero policy).
    """
    capacity = n["hotel"].map(cap).to_numpy() * s["cap_factor"]
    booked = np.round(s["booked_cap"] * capacity)
    advice = n["k"].to_numpy() if k is None else np.full(len(n), k)
    euro = profit_physical(
        advice, n["actual"], booked, capacity, n["adr"], r, s["w"], s["sale_probability"]
    )
    return float(np.mean(euro))


def scenario(o: Setup, saved: dict, period: str = "validation") -> pd.DataFrame:
    """Every scenario from the grid: the euros per full night of every model and of the
    zero policy.
    """
    r = o.cfg["amounts"]["r"]
    rows = []
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        s = dict(zip(keys, values, strict=True))
        row = {**s}
        for kind in NAMES:
            n = nights_with_advice(saved, o, kind, period)
            row[f"euro_{kind}"] = scenario_euro(n, o.cap, s, r)
            if kind == "boosting":
                row["euro_zero_policy"] = scenario_euro(n, o.cap, s, r, k=0)
                row["walked_boosting"] = walked(n, o.cap, s)
        row["boosting_min_rule_of_thumb"] = row["euro_boosting"] - row["euro_rule_of_thumb"]
        row["boosting_min_zero_policy"] = row["euro_boosting"] - row["euro_zero_policy"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table["period"] = period
    return table


def walked(n: pd.DataFrame, cap: dict, s: dict) -> float:
    """Mean number of guests moved per full night under scenario `s`."""
    capacity = n["hotel"].map(cap).to_numpy() * s["cap_factor"]
    return float(
        np.mean(
            np.maximum(
                np.round(s["booked_cap"] * n["hotel"].map(cap).to_numpy() * s["cap_factor"])
                - n["actual"]
                + np.floor(s["sale_probability"] * n["k"])
                - capacity,
                0,
            )
        )
    )


def run_scenario(o: Setup) -> pd.DataFrame:
    """E8: does boosting stay better than the rule of thumb if the business assumptions differ?"""
    exp = load_experiment("e8_business")
    _, saved = model_comparison(o)
    table = pd.concat([scenario(o, saved, "validation"), scenario(o, saved, "test")])
    path = o.cfg["results"] / "audit" / "business_scenario.csv"
    table.to_csv(path, index=False, float_format="%.3f")
    val = table[table["period"] == "validation"]
    figure = o.cfg["results"] / "figures" / "business_scenario.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig = draw_scenario(val, GRID["w"], figure)
    summary = {
        "share_boosting_ge_rule_of_thumb": float((val["boosting_min_rule_of_thumb"] >= 0).mean()),
        "share_boosting_ge_zero_policy": float((val["boosting_min_zero_policy"] >= 0).mean()),
        "worst_10pct_boosting_min_rule_of_thumb": float(
            val["boosting_min_rule_of_thumb"].quantile(0.10)
        ),
        "share_ranking_equal_test": float(
            (table[table["period"] == "test"]["boosting_min_rule_of_thumb"] >= 0).mean()
        ),
    }
    summary["business_robust"] = summary["share_boosting_ge_rule_of_thumb"] >= 0.90
    logger.info("Business stress test: %s", summary)
    (o.cfg["results"] / "audit" / "business_scenario_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with experimentrun("e8_business", "scenario's", exp, o.cfg):
        log_metrics({f"business.{k}": v for k, v in summary.items()})
        log_table(table, path.name)
        log_figure(fig, "business_scenario.png")
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- roi


def full_nights_per_month(o: Setup) -> float:
    """Measured: the mean number of fully booked hotel nights per month in the training."""
    full = o.occupied.copy()
    full["full"] = full["occupied"] >= o.cfg["advice"]["fully_booked_from"] * full["hotel"].map(
        o.cap
    )
    full = full[full["night"] <= o.g["training_end"]]
    return float(full.groupby(full["night"].dt.to_period("M"))["full"].sum().mean())


def infrastructure(o: Setup, assumptions: dict) -> tuple[float, str]:
    """Infrastructure cost per month: measured if costs.json exists, otherwise assumed."""
    path = o.cfg["results"] / "serving" / "costs.json"
    costs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    infra_month = costs.get(
        "local_eur_per_month", assumptions["infrastructure_eur_per_month_assumption"]
    )
    infra_source = "gemeten (results/serving/costs.json)" if costs else "assumed"
    return infra_month, infra_source


def roi_scenarios(val: pd.DataFrame) -> dict:
    """Δ € per full night in three scenarios: p10, base and p90 of the business stress test."""
    basis = val[
        (val["booked_cap"] == 1.0)
        & (val["sale_probability"] == 1.0)
        & (val["cap_factor"] == 1.0)
        & (val["w"] == 2.0)
    ]
    return {
        "pessimistic": val["boosting_min_rule_of_thumb"].quantile(0.10),
        "basis": float(basis["boosting_min_rule_of_thumb"].iloc[0]),
        "optimistic": val["boosting_min_rule_of_thumb"].quantile(0.90),
    }


def roi_row(name: str, delta: float, full: float, infra: tuple, assumptions: dict) -> dict:
    """The ROI of one scenario per month, with the source of each number (measured or assumed)."""
    infra_month, infra_source = infra
    maintenance = assumptions["maintenance_hours_per_month"][name] * assumptions["hourly_rate_eur"]
    gross = delta * full
    net = gross - infra_month - maintenance
    one_off = assumptions["development_hours"] * assumptions["hourly_rate_eur"]
    return {
        "scenario": name,
        "delta_euro_per_full_night": delta,
        "full_nights_per_month": full,
        "gross_eur_per_month": gross,
        "infrastructure_eur_per_month": infra_month,
        "maintenance_eur_per_month": maintenance,
        "net_eur_per_month": net,
        "one_off_eur": one_off,
        "payback_time_months": one_off / net if net > 0 else np.inf,
        "source_delta": "gemeten op de validatie, scenario uit business_scenario.csv",
        "source_full_nights": "gemeten: bezetting in de training",
        "source_infrastructure": infra_source,
        "source_maintenance_and_rate": "aangenomen (configs/roi.yaml)",
    }


def levers(scenarios: dict, full: float, basis: pd.Series, assumptions: dict) -> dict:
    """For the tornado: each assumption separately to its lower and upper limit, the rest
    at base.
    """
    rate = assumptions["hourly_rate_eur"]
    return {
        "Δ € per volle nacht (p10–p90 scenario's)": (
            scenarios["pessimistic"] * full,
            scenarios["optimistic"] * full,
        ),
        "volle nachten per maand (±30 %)": (
            0.7 * basis["gross_eur_per_month"],
            1.3 * basis["gross_eur_per_month"],
        ),
        "maintenance_hours": (
            -assumptions["maintenance_hours_per_month"]["pessimistic"] * rate,
            -assumptions["maintenance_hours_per_month"]["optimistic"] * rate,
        ),
        "uurtarief (±50 %)": (
            -1.5 * basis["maintenance_eur_per_month"],
            -0.5 * basis["maintenance_eur_per_month"],
        ),
    }


def roi(o: Setup) -> pd.DataFrame:
    """E8b: an ROI estimate per month in three scenarios, with a tornado of the assumptions."""
    exp = load_experiment("e8b_roi")
    assumptions = yaml.safe_load((PROJECT / "configs" / "roi.yaml").read_text(encoding="utf-8"))
    scen = pd.read_csv(o.cfg["results"] / "audit" / "business_scenario.csv")
    full = full_nights_per_month(o)
    infra = infrastructure(o, assumptions)
    scenarios = roi_scenarios(scen[scen["period"] == "validation"])
    table = pd.DataFrame(
        [roi_row(name, delta, full, infra, assumptions) for name, delta in scenarios.items()]
    )
    out = o.cfg["results"] / "business"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "roi.csv", index=False, float_format="%.2f")
    basis = table.set_index("scenario").loc["basis"]
    fig = draw_tornado(
        levers(scenarios, full, basis, assumptions),
        o.cfg["results"] / "figures" / "roi_tornado.png",
    )
    with experimentrun("e8b_roi", "roi", exp, o.cfg):
        log_metrics(
            {f"business.net_{r['scenario']}": r["net_eur_per_month"] for _, r in table.iterrows()}
        )
        log_table(table, "roi.csv")
        log_figure(fig, "roi_tornado.png")
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- relation


def relation_sources(audit: Path) -> pd.DataFrame:
    """All variants from the experiments with their MAE and euros (and bias and risk if
    measured).
    """
    sources = []
    for file, name_column in [
        ("experiments.csv", "variant"),
        ("complexity.csv", "step"),
        ("features.csv", "featureset"),
        ("weighting.csv", "variant"),
    ]:
        path = audit / file
        if path.exists():
            t = pd.read_csv(path)
            t = t[
                [name_column, "mae", "euro_per_full_night"]
                + [k for k in ("bias", "too_many") if k in t]
            ]
            sources.append(t.rename(columns={name_column: "variant"}).assign(source=file))
    rolling = audit / "rolling_origin.csv"
    if rolling.exists():
        r = pd.read_csv(rolling)
        r = r[r["hotel"] == "both"].assign(
            variant=lambda d: d["model"] + " " + d["fold"], source="rolling_origin.csv"
        )
        sources.append(r[["variant", "mae", "euro_per_full_night", "bias", "too_many", "source"]])
    table = pd.concat(sources, ignore_index=True)
    # The weighted variant without recalibration (MAE 27) is an outlier
    return table[table["mae"] < 15]


def relation(o: Setup) -> pd.DataFrame:
    """Over all variants from the experiments: is the ML metric related to the business metric?"""
    exp = load_experiment("e8c_relation")
    audit = o.cfg["results"] / "audit"
    table = relation_sources(audit)
    rho, p = spearmanr(table["mae"], table["euro_per_full_night"])
    with_risk = table.dropna(subset=["bias", "too_many"])
    rho_b, p_b = spearmanr(with_risk["bias"].abs(), with_risk["too_many"])
    summary = pd.DataFrame(
        [
            {"relation": "MAE en € per volle nacht", "spearman_rho": rho, "p": p, "n": len(table)},
            {
                "relation": "|bias| en te veel",
                "spearman_rho": rho_b,
                "p": p_b,
                "n": len(with_risk),
            },
        ]
    )
    summary.to_csv(audit / "metric_relation.csv", index=False, float_format="%.4f")
    fig = draw_relation(table, rho, o.cfg["results"] / "figures" / "mae_vs_euro.png")
    with experimentrun("e8c_relation", "relation", exp, o.cfg):
        log_metrics(
            {
                "relation.rho_mae_euro": rho,
                "relation.p_mae_euro": p,
                "relation.rho_bias_too_many": rho_b,
            }
        )
        log_table(summary, "metric_relation.csv")
        log_figure(fig, "mae_vs_euro.png")
    plt.close(fig)
    return summary


TASKS = {"scenario": run_scenario, "roi": roi, "relation": relation}


@stop_on_error()
def main(argv: list[str]) -> None:
    """python -m src.research.business <task|everything>: business stress test, ROI, MAE
    and euros.
    """
    if not argv or any(a not in [*TASKS, "everything"] for a in argv):
        raise SystemExit(f"python -m src.research.business {{{','.join([*TASKS, 'everything'])}}}")
    cfg = load_config()
    set_up_logging(cfg, "business")
    taken = list(TASKS) if "everything" in argv else argv
    o = Setup(load_data(cfg["data"]["path"]), cfg, test_toegestaan="scenario" in taken)
    for task in taken:
        TASKS[task](o)


if __name__ == "__main__":
    main(sys.argv[1:])
