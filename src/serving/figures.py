"""The figures for the software metric and the deployment (part 3), from the CSVs in results/.

python -m src.serving.figures

Creates in results/figures/:

software_phases.png  where the time goes: median time per phase of the core, per workload
software_scale.png   latency against the number of booking-nights (core and fresh process)
mode.png             batch, online, model loaded per request (lesson 07 p. 8, with our own model)
serving_load.png     p95 against the offered load, 1, 2 and 4 containers
sizing_pareto.png    CPU per advice against p95, per infrastructure

The shared layout (source, paths, the limit of 1,000 ms) comes from src.figures.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..figures import OUT, RES, plt, source
from ..logbook import set_up_logging

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)
# The software metric: p95 of POST /advice ≤ 1,000 ms (slo.normal in configs/benchmark.yaml).
LIMIT_MS = 1000


def software_phases() -> Path:
    """Where the time goes: median time per phase of the core, per workload."""
    raw = pd.read_csv(RES / "software" / "raw_runs.csv", low_memory=False)
    core = raw[(raw["session"] == "phase1") & (raw["target"] == "core")]
    phases = ["schema", "scope", "predict", "aggregate", "advice", "validate_advice"]
    order = ["smoke", "normal", "short_stay", "long_stay", "scale_10k", "scale_100k"]
    table = core.groupby("workload")[[f"phase_{f}_ms" for f in phases]].median().reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    below = np.zeros(len(table))
    for phase in phases:
        values = table[f"phase_{phase}_ms"].to_numpy()
        ax.bar(table.index, values, bottom=below, label=phase)
        below += values
    ax.set_yscale("log")
    ax.set_ylabel("median time per phase (ms, log)")
    ax.set_title("Where the time goes in an advice job (core, without HTTP)", fontsize=10)
    ax.legend(fontsize=8, ncols=3)
    source(ax, "results/software/raw_runs.csv, session phase1")
    fig.tight_layout()
    path = OUT / "software_phases.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def software_scale() -> Path:
    """Latency against the number of booking-nights, for the core and a fresh process."""
    s = pd.read_csv(RES / "software" / "summary.csv")
    s = s[s["session"] == "phase1"]
    workload_file = json.loads((RES / "software" / "workloads.json").read_text(encoding="utf-8"))[
        "workloads"
    ]
    s = s.assign(nights=s["workload"].map(lambda w: workload_file[w]["n_booking_nights"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for target, color in [("core", "#2b6cb0"), ("cli", "#b7791f")]:
        g = s[s["target"] == target].sort_values("nights")
        ax.plot(g["nights"], g["p95_ms"], marker="o", color=color, label=f"{target}: p95")
        ax.plot(g["nights"], g["p50_ms"], ls="--", color=color, alpha=0.6, label=f"{target}: p50")
    ax.axhline(LIMIT_MS, color="#c53030", ls=":", label="limit 1,000 ms (primary: HTTP)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("booking-nights in the input (log)")
    ax.set_ylabel("latency (ms, log)")
    ax.set_title("Scaling: from 76 to 100,000 bookings", fontsize=10)
    ax.legend(fontsize=8)
    source(ax, "results/software/summary.csv")
    fig.tight_layout()
    path = OUT / "software_scale.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def mode() -> Path:
    """Batch, online and model loaded per request side by side (lesson 07 p. 8)."""
    m = pd.read_csv(RES / "software" / "mode.csv")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(m["variant"], m["p50_ms"], color=["#2f855a", "#b7791f", "#c53030"])
    ax.axvline(LIMIT_MS, color="#c53030", ls=":", label="limit 1,000 ms")
    ax.set_xscale("log")
    ax.set_xlabel("time per advice night, 358 bookings (ms, log)")
    for i, v in enumerate(m["p50_ms"]):
        ax.annotate(
            f"{v:,.0f} ms".replace(",", " "),
            (v, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    ax.set_title("Batch against online (lesson 07 p. 8, with our own model)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    source(ax, "results/software/mode.csv")
    fig.tight_layout()
    path = OUT / "mode.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def serving_load() -> Path:
    """p95 against the offered load, with 1, 2 and 4 containers."""
    b = pd.read_csv(RES / "serving" / "load.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for variant, g in b.groupby("variant"):
        ax.plot(g["offered_rps"], g["p95_ms"], marker="o", label=variant)
        error = g[g["error_rate"] >= 0.01]
        ax.scatter(
            error["offered_rps"], error["p95_ms"], marker="x", s=80, color="#c53030", zorder=3
        )
    ax.axhline(LIMIT_MS, color="#c53030", ls=":", label="limit 1,000 ms")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("offered requests per second (log)")
    ax.set_ylabel("p95 latency (ms, log)")
    ax.set_title(
        "What breaks first? Containers of 0.5 vCPU behind nginx (× = ≥ 1% errors)", fontsize=10
    )
    ax.legend(fontsize=8)
    source(ax, "results/serving/load.csv")
    fig.tight_layout()
    path = OUT / "serving_load.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def sizing_pareto() -> Path:
    """CPU per advice against p95, per infrastructure: which one is enough."""
    s = pd.read_csv(RES / "serving" / "sizing.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, r in s.iterrows():
        label = f"{r['cpus']} vCPU, {r['memory']}, {int(r['threads'])} thread(s)"
        ax.scatter(r["cpu_s_per_advice"], r["p95_ms"], s=50)
        ax.annotate(
            label,
            (r["cpu_s_per_advice"], r["p95_ms"]),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=7,
        )
    ax.axhline(LIMIT_MS, color="#c53030", ls=":", label="limit 1,000 ms")
    ax.set_xlabel("CPU seconds per advice (the cost)")
    ax.set_ylabel("p95 latency (ms)")
    ax.set_ylim(0, 1100)
    ax.set_title(
        "Infrastructure: every combination meets the limit; the smallest is enough", fontsize=10
    )
    ax.legend(fontsize=8)
    source(ax, "results/serving/sizing.csv")
    fig.tight_layout()
    path = OUT / "sizing_pareto.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> None:
    """Draw the figures of the software metric and log where each figure is."""
    set_up_logging(load_config(), "figures")
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (software_phases, software_scale, mode, serving_load, sizing_pareto):
        logger.info("Figure written to %s", make())


if __name__ == "__main__":
    main()
