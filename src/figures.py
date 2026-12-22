"""The drawing functions: src.evaluate calculates, this module draws.

For src.evaluate: draw_profit_curve and draw_calibration. The figures of the research are here too;
they are drawn by the commands that produce the numbers: src.research.robustness (risk per month,
rolling origin, complexity, bootstrap, calibration with intervals) and src.research.business
(scenarios, ROI, MAE against euros). The figures of the software metric and the deployment
(part 3) are in src.serving.figures.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from .config import PROJECT  # noqa: E402

RES = PROJECT / "results"
OUT = RES / "figures"


# One color per model, in a fixed order. With country: the same color, a dashed line.
COLOR = {"rule_of_thumb": "#2a78d6", "logreg": "#eb6834", "boosting": "#1baf7a"}
INK, INK_SOFT, GRID = "#1f1f1e", "#5f5e58", "#e4e3df"


def source(ax, text: str) -> None:
    """Put the source of the numbers below a chart."""
    ax.annotate(f"source: {text}", (0, -0.2), xycoords="axes fraction", fontsize=7, color="#666")


def formatting(ax) -> None:
    """Quiet axes: only a light grid, no frame at the right and the top."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)


def draw_profit_curve(curve: pd.DataFrame, confidence: float, path) -> None:
    """Euros per full night against the confidence, validation and test side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, period in zip(axes, ["validation", "test"], strict=True):
        part = curve[curve["period"] == period]
        for kind, line in part.groupby("kind", sort=False):
            ax.plot(line["confidence"], line["euro"], color=COLOR[kind], linewidth=2, label=kind)
            top = line.loc[line["euro"].idxmax()]
            ax.plot(top["confidence"], top["euro"], "o", color=COLOR[kind], markersize=8)
            ax.annotate(
                kind,
                (line["confidence"].iloc[-1], line["euro"].iloc[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                color=INK,
                fontsize=9,
                va="center",
            )
        ax.axvline(confidence, color=INK_SOFT, linewidth=1, linestyle="--")
        ax.text(confidence, ax.get_ylim()[1], f" {confidence:.2f}", color=INK_SOFT, fontsize=9)
        ax.set_title(period.capitalize(), color=INK, fontsize=11, loc="left")
        ax.set_xlabel("confidence: P(at least k cancellations)", color=INK_SOFT, fontsize=9)
        formatting(ax)
    axes[0].set_ylabel("€ per fully booked night", color=INK_SOFT, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(
        "Profit per fully booked night by confidence (dot: highest point)",
        color=INK,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def draw_calibration(outcome: dict, path) -> None:
    """Predicted against actual number of cancellations per hotel-night, per model."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 0.6], [0, 0.6], color=INK_SOFT, linewidth=1, linestyle="--")
    ax.text(0.45, 0.47, "perfectly calibrated", color=INK_SOFT, fontsize=9, rotation=40)
    for (kind, country), u in outcome["per_variant"].items():
        if country:
            continue
        actual, predicted = calibration_curve(
            u["validation"]["y"], u["validation"]["p"], n_bins=10, strategy="quantile"
        )
        # With few distinct probabilities (the rule of thumb) deciles coincide: sort.
        order = np.argsort(predicted)
        predicted, actual = predicted[order], actual[order]
        ax.plot(predicted, actual, "-o", color=COLOR[kind], linewidth=2, markersize=5, label=kind)
    ax.set_xlabel("predicted probability (mean per decile)", color=INK_SOFT, fontsize=9)
    ax.set_ylabel("actual share of cancellations", color=INK_SOFT, fontsize=9)
    ax.set_title(
        "Calibration on validation: is 20% really 20%?", color=INK, fontsize=11, loc="left"
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    formatting(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


# ------------------------------------------------------------ figures of src.research.robustness


def draw_risk(table: pd.DataFrame, limit: float, path: Path):
    """Too many per hotel and month, per model, with the 90% block bootstrap and the risk limit."""
    models = ["rule_of_thumb", "logreg", "boosting"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for i, hotel in enumerate(["City Hotel", "Resort Hotel"]):
        for j, model in enumerate(models):
            ax = axes[i, j]
            g = table[(table["hotel"] == hotel) & (table["model"] == model)].sort_values("month")
            x = np.arange(len(g))
            color = np.where(g["period"] == "validation", "#2b6cb0", "#b7791f")
            ax.errorbar(
                x,
                g["too_many"],
                yerr=[
                    g["too_many"] - g["block7_low"].fillna(g["too_many"]),
                    g["block7_high"].fillna(g["too_many"]) - g["too_many"],
                ],
                fmt="none",
                ecolor="#999999",
                capsize=2,
            )
            ax.scatter(x, g["too_many"], c=color, zorder=3, s=22)
            ax.axhline(limit, color="#c53030", lw=1, ls="--")
            ax.set_xticks(x, g["month"], rotation=60, fontsize=7)
            ax.set_title(f"{model} · {hotel}", fontsize=9)
            if j == 0:
                ax.set_ylabel("share of nights with too many rooms")
    fig.suptitle(
        "Too many per hotel and month (blue: validation, orange: test, only diagnosis)."
        " Line: risk limit 20%. Bars: 90% block bootstrap (7 days)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def draw_bootstrap(table: pd.DataFrame, path: Path):
    """Per comparison the 90% interval over single nights and over blocks of 1 to 28 days."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    lengths = ["single_nights", "block1", "block7", "block14", "block28"]
    for i, row in table.iterrows():
        for j, length in enumerate(lengths):
            y = i + (j - 2) * 0.13
            ax.plot(
                [row[f"{length}_low"], row[f"{length}_high"]],
                [y, y],
                color=f"C{j}",
                lw=2,
                label=length if i == 0 else None,
            )
        ax.plot(row["difference"], i, "k|", ms=12)
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(
        range(len(table)),
        [f"{v} ({e})" for v, e in zip(table["comparison"], table["unit"], strict=True)],
        fontsize=8,
    )
    ax.set_xscale("symlog", linthresh=1)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(
        "90% interval of the difference per night: single nights against blocks of days"
        " (validation)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def draw_rolling(table: pd.DataFrame, path: Path):
    """The MAE per quarter of the rolling origin, per model, for both hotels and per hotel."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, hotel in zip(axes, ["both", "City Hotel", "Resort Hotel"], strict=True):
        for kind in ["rule_of_thumb", "logreg", "boosting"]:
            g = table[(table["hotel"] == hotel) & (table["model"] == kind)]
            ax.plot(g["fold"], g["mae"], marker="o", label=kind)
        ax.set_title(hotel, fontsize=9)
        ax.set_xlabel("evaluation block (quarter)")
    axes[0].set_ylabel("MAE per hotel-night")
    axes[0].legend(fontsize=8)
    fig.suptitle("Rolling origin: each quarter fitted on everything before the embargo", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def draw_complexity(table: pd.DataFrame, limit_ms: float, path: Path):
    """The complexity ladder: MAE against the p95 latency, with the latency limit."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for _, row in table.iterrows():
        color = "#2f855a" if row["chosen"] else ("#2b6cb0" if row["within_limits"] else "#c53030")
        ax.scatter(row["core_p95_ms"], row["mae"], s=50, color=color, zorder=3)
        ax.annotate(
            row["step"].split(" ", 1)[0],
            (row["core_p95_ms"], row["mae"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axvline(limit_ms, color="#c53030", ls="--", lw=1, label="limit p95 = 1,000 ms")
    ax.set_xscale("log")
    ax.set_xlabel("p95 latency of the core, normal workload (ms, log)")
    ax.set_ylabel("MAE per hotel-night (validation)")
    ax.set_title(
        "Complexity ladder (lesson 06 p. 23): optimise MAE, latency is the constraint", fontsize=9
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def draw_calibration_table(table: pd.DataFrame, path: Path):
    """Calibration per hotel: mean probability against share per bin, 95% Wilson interval."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for (kind, hotel), g in table.groupby(["model", "hotel"], sort=False):
        ax = axes[["City Hotel", "Resort Hotel"].index(hotel)]
        xs, ys = g["mean_probability"].to_numpy(), g["share"].to_numpy()
        ax.errorbar(
            xs,
            ys,
            yerr=[ys - g["wilson95_low"].to_numpy(), g["wilson95_high"].to_numpy() - ys],
            marker="o",
            ms=4,
            capsize=2,
            label=f"{kind} (ECE {g['ece'].iloc[0]:.3f})",
        )
        ax.set_title(hotel, fontsize=9)
    for ax in axes:
        ax.plot([0, 0.6], [0, 0.6], color="#888888", lw=1, ls="--")
        ax.set_xlabel("mean predicted probability (10 quantile bins)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("observed share, with 95% Wilson interval")
    fig.suptitle("Calibration per hotel on the validation set", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


# ------------------------------------------------------------ figures of src.research.business


def draw_scenario(table: pd.DataFrame, w_values: list, path: Path):
    """Business stress: boosting − rule of thumb per scenario, one panel per cost of walking."""
    fig, axes = plt.subplots(1, len(w_values), figsize=(14, 3.6), sharey=True)
    basis = table[table["cap_factor"] == 1.0]
    limit = np.abs(basis["boosting_min_rule_of_thumb"]).max()
    for ax, w in zip(axes, w_values, strict=True):
        g = basis[basis["w"] == w].pivot(
            index="sale_probability", columns="booked_cap", values="boosting_min_rule_of_thumb"
        )
        image = ax.imshow(g.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit, origin="lower")
        ax.set_xticks(range(len(g.columns)), [f"{c:.2f}" for c in g.columns])
        ax.set_yticks(range(len(g.index)), [f"{i:.1f}" for i in g.index])
        for (i, j), v in np.ndenumerate(g.to_numpy()):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"w = {w}", fontsize=9)
        ax.set_xlabel("booked / capacity at T")
    axes[0].set_ylabel("probability of selling an extra room")
    fig.colorbar(image, ax=axes, shrink=0.8, label="€ per full night: boosting − rule of thumb")
    fig.suptitle(
        "Business stress (validation, estimated capacity): blue = boosting better", fontsize=9
    )
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def draw_tornado(levers: dict, path: Path):
    """Which assumption moves the net value of the ROI the most? One bar per assumption."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, (low, high) in enumerate(levers.values()):
        ax.barh(i, high - low, left=low, color="#2b6cb0")
    ax.set_yticks(range(len(levers)), list(levers), fontsize=8)
    ax.set_xlabel("contribution to the net value per month (€), other assumptions at base")
    ax.set_title("Which assumption moves the net value the most?", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def draw_relation(table: pd.DataFrame, rho: float, path: Path):
    """MAE against euros per full night, over all variants of the experiments."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for source_, g in table.groupby("source"):
        ax.scatter(g["mae"], g["euro_per_full_night"], label=source_, s=22)
    ax.set_xlabel("MAE per hotel-night")
    ax.set_ylabel("€ per full night (euro proxy)")
    ax.set_title(
        f"ML metric against business metric: Spearman ρ = {rho:.2f} (n = {len(table)})",
        fontsize=9,
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig
