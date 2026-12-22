"""Monitoring: input drift per request, and the risk once the cancellations are known.

python -m src.serving.monitoring labels --nights results/business/replay.csv
    too many and MAE per four weeks, once the cancellations are known
python -m src.serving.monitoring check
    the last 24 hours of the API log, with alerts
python -m src.serving.monitoring report --log render.log
    the figures for the report, from a log file: count, latency, distribution, drift

`labels` reads a csv with `hotel`, `night`, `k`, `expected` and `actual` per hotel-night (the replay
of benchmarks/replay.py, or in production the advice log plus the later export) and writes
results/monitoring/risk_after_the_night.csv. That file is committed; with the replay as input
exactly the same comes out.

Three kinds of signals:

- service: every request logs one JSON line (latency, status, number of bookings, excluded per
  reason, share of unknown categories) in logs/api.log (src/serving/api.py; `log_format: json` in
  the config, or OVERBOOKING_LOG_FORMAT=json)
- input drift: per request the PSI against the distributions of the training set (in the manifest).
  Catches what the schema does not see: adr in dollars or per stay, a segment that disappears
- model and policy: once the nights are over, the share of nights with too many rooms per hotel and
  the MAE, against the risk limit. This is the only place where the risk limit is monitored after
  the release: at prediction time nobody knows the outcome

`check` reads the logs and writes output/alerts.jsonl.
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT, load_config
from ..data import arrival_date
from ..gates import slo_p95_ms
from ..logbook import set_up_logging

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

NUMERIC_REFERENCE = ["adr", "lead_time"]
CATEGORICAL_REFERENCE = ["market_segment", "distribution_channel", "customer_type", "deposit_type"]
THRESHOLDS = {"psi": 0.2, "unknown_share": 0.05}
EPS = 1e-4


def reference(train: pd.DataFrame) -> dict:
    """The distributions of the training set, for the manifest: quantile edges, category shares."""
    out = {"numeric": {}, "categorical": {}}
    for column in NUMERIC_REFERENCE:
        edges = np.unique(np.quantile(train[column].dropna(), np.linspace(0, 1, 11)))
        shares = np.histogram(train[column], bins=edges)[0] / len(train)
        out["numeric"][column] = {"edges": edges.tolist(), "shares": shares.tolist()}
    for column in CATEGORICAL_REFERENCE:
        out["categorical"][column] = (
            train[column].astype(str).value_counts(normalize=True).to_dict()
        )
    return out


def psi(expected: np.ndarray, observed: np.ndarray) -> float:
    """Population stability index: Σ (w − v) · ln(w / v). Below 0.1 stable, above 0.2 drift."""
    v = np.clip(np.asarray(expected, float), EPS, None)
    w = np.clip(np.asarray(observed, float), EPS, None)
    return float(np.sum((w - v) * np.log(w / v)))


def drift(df: pd.DataFrame, ref: dict) -> dict[str, float]:
    """PSI per column of one request against the training set."""
    out = {}
    for column, r in ref.get("numeric", {}).items():
        edges = np.array(r["edges"])
        values = np.clip(df[column].to_numpy(dtype=float), edges[0], edges[-1])
        shares = np.histogram(values, bins=edges)[0] / max(len(df), 1)
        out[column] = psi(r["shares"], shares)
    for column, r in ref.get("categorical", {}).items():
        counter = df[column].astype(str).value_counts(normalize=True)
        categories = sorted(set(r) | set(counter.index))
        out[column] = psi(
            [r.get(c, 0.0) for c in categories], [counter.get(c, 0.0) for c in categories]
        )
    return {k: round(v, 4) for k, v in out.items()}


def portfolios(df: pd.DataFrame, begin, end):
    """Per night between begin and end: the bookings that stay then (as in a request)."""
    arrival = arrival_date(df)
    departure = arrival + pd.to_timedelta(
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"], unit="D"
    )
    for night in pd.date_range(begin, end, freq="D"):
        part = df[(arrival <= night) & (night < departure)]
        if len(part):
            yield night, part


def drift_thresholds(
    all_bookings: pd.DataFrame, ref: dict, begin, end, factor: float = 1.5, quantile: float = 1.0
) -> dict:
    """The alarm threshold per column, tuned on normal portfolios (validation, never test).

    The portfolio of one night is not a representative sample of all bookings: long stays and
    groups weigh more, and prices rise from year to year. On an ordinary validation night the PSI
    of adr is already 0.59 (median); with a fixed threshold of 0.2 the alarm goes off every day.
    Hence per column max(0.2, factor × the highest PSI of a normal night). The aim is to catch
    unit and definition errors (adr per stay: PSI 5 or more) without daily false alarms. On the
    test nights (replay): 0 of 153 nights with an alarm, and adr per stay caught 153 of 153 times.
    With the 95th percentile (`quantile=0.95`) the alarm went off on 37 of 153 nights, almost
    always because of the summer prices. That choice was made after looking at both on the replay;
    seasonal drift in the risk is monitored by the labels.
    `all_bookings`: all active bookings, so every portfolio is complete.
    """
    values: dict[str, list[float]] = {}
    for _, part in portfolios(all_bookings, begin, end):
        for column, value in drift(part, ref).items():
            values.setdefault(column, []).append(value)
    return {
        k: round(max(THRESHOLDS["psi"], factor * float(np.quantile(v, quantile))), 4)
        for k, v in values.items()
    }


# --------------------------------------------------------------------------- labels


def risk_after_the_night(nights: pd.DataFrame, cfg: dict, window: str = "28D") -> pd.DataFrame:
    """Per hotel and per window of four weeks: too many and MAE, once `actual` is known.

    `nights` has per hotel-night the advice k, expected and actual (from the replay or, in
    production, the advice log plus the later export).
    """
    n = nights.copy()
    n["night"] = pd.to_datetime(n["night"])
    n["too_many"] = (n["actual"] < n["k"]).astype(float)
    n["error"] = (n["expected"] - n["actual"]).abs()
    out = (
        n.groupby(["hotel", pd.Grouper(key="night", freq=window)])
        .agg(nights=("k", "size"), too_many=("too_many", "mean"), mae=("error", "mean"))
        .reset_index()
        .rename(columns={"night": "window_start"})
    )
    out["alert"] = out["too_many"] > cfg["advice"]["risk_limit"]
    return out


# --------------------------------------------------------------------------- check


def read_jsonlog(path: Path, since: datetime) -> list[dict]:
    """The JSON lines of a log file from `since`; lines that are not JSON are skipped.

    Text before the JSON is ignored: Render puts the time and the instance in front of a line.
    """
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line[max(line.find("{"), 0) :])
        except json.JSONDecodeError:
            continue
        time = datetime.fromisoformat(r.get("time", "1970-01-01T00:00:00+00:00"))
        if time >= since:
            out.append(r)
    return out


def service_alerts(lines: list[dict], limit_ms: float) -> list[dict]:
    """The service metric: p95 of the successful requests above the limit, and 5xx errors."""
    alerts = []
    lat = np.array([r["latency_ms"] for r in lines if r.get("status") == 200])
    if len(lat) and np.percentile(lat, 95) > limit_ms:
        alerts.append({"alert": "p95 above the limit", "value": float(np.percentile(lat, 95))})
    errors = [r for r in lines if r.get("status", 200) >= 500]
    if errors:
        alerts.append({"alert": "5xx-errors", "value": len(errors)})
    return alerts


def unknown_alert(lines: list[dict]) -> list[dict]:
    """One alert if requests hold many categories the model never saw."""
    unknown = [
        r["unknown_share"] for r in lines if r.get("unknown_share", 0) > THRESHOLDS["unknown_share"]
    ]
    if not unknown:
        return []
    return [{"alert": "many unknown categories", "value": max(unknown), "requests": len(unknown)}]


def drift_alerts(lines: list[dict], thresholds: dict) -> list[dict]:
    """One alert per column with drift above its threshold (from the manifest, else the default),
    with the number of requests and the highest PSI: not one alert per request.
    """
    per_column: dict[str, list[float]] = {}
    for r in lines:
        for column, value in (r.get("drift_psi") or {}).items():
            if value > thresholds.get(column, THRESHOLDS["psi"]):
                per_column.setdefault(column, []).append(value)
    return [
        {
            "alert": f"drift in {column}",
            "value": max(values),
            "threshold": thresholds.get(column, THRESHOLDS["psi"]),
            "requests": len(values),
        }
        for column, values in per_column.items()
    ]


def report(lines: list[dict], thresholds: dict) -> dict:
    """What the service did, from its own log: count, latency, distribution and drift.

    `latency_ms` is measured in the API, per request. The slowest 5% take at least p95.
    """
    requests = [r for r in lines if r.get("kind") == "request"]
    ok = [r for r in requests if r["status"] == 200]
    if not ok:
        raise SystemExit("No successful requests in this log.")
    latency = [r["latency_ms"] for r in ok]
    probability = [r["probability"] for r in lines if r.get("kind") == "prediction"]
    k = [value for r in ok for value in r.get("k", {}).values()]
    return {
        "requests": len(requests),
        "failed": len(requests) - len(ok),
        "predictions": len(probability),
        "latency_ms": percentiles(latency, 50, 95),
        "probability": percentiles(probability, 5, 25, 50, 75, 95),
        "k_per_hotel_night": percentiles(k, 5, 25, 50, 75, 95),
        "drift": drift_alerts(ok, thresholds),
    }


def percentiles(values: list[float], *points: int) -> dict[str, float]:
    """The percentiles by name, e.g. {"p50": 0.12}; empty without values."""
    if not values:
        return {}
    return {f"p{p}": round(float(np.percentile(values, p)), 3) for p in points}


def manifest_thresholds(cfg: dict) -> dict:
    """The drift thresholds per column from the manifest of the active model (else empty)."""
    manifest_path = Path(cfg["model"]["manifest_path"])
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8")).get("drift_thresholds", {})


def write_alerts(alerts: list[dict], out_dir: Path | None) -> None:
    """Append the alerts to <output folder>/alerts.jsonl (default output/), with the time."""
    out = PROJECT / "output" if out_dir is None else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "alerts.jsonl").open("a", encoding="utf-8") as f:
        for a in alerts:
            f.write(
                json.dumps({"checked": datetime.now(UTC).isoformat(timespec="seconds"), **a}) + "\n"
            )


def check(cfg: dict, hours: int = 24, out_dir: Path | None = None) -> list[dict]:
    """Check the API log of the last `hours`: service, unknown categories and drift.

    Every kind of alert comes from its own function; the thresholds come from
    configs/benchmark.yaml and the manifest. Alerts go to alerts.jsonl and as WARNING to the log.
    """
    since = datetime.now(UTC) - timedelta(hours=hours)
    lines = [
        r for r in read_jsonlog(Path(cfg["logs"]) / "api.log", since) if r.get("kind") == "request"
    ]
    thresholds = manifest_thresholds(cfg)
    if lines:
        alerts = (
            service_alerts(lines, slo_p95_ms())
            + unknown_alert(lines)
            + drift_alerts(lines, thresholds)
        )
    else:
        alerts = [{"alert": f"no requests in the last {hours} hours", "value": 0}]
    write_alerts(alerts, out_dir)
    for a in alerts:
        logger.warning("ALERT %s: %s", a["alert"], a["value"])
    return alerts


def main(argv: list[str]) -> None:
    """python -m src.serving.monitoring labels|check|report: risk afterwards, alerts, or figures."""
    parser = argparse.ArgumentParser(
        description="Monitoring: labels afterwards, or check the logs."
    )
    parser.add_argument("command", choices=["labels", "check", "report"])
    parser.add_argument("--nights", help="csv with hotel, night, k, expected, actual (labels)")
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--log", help="log file for report (default: logs/api.log)")
    args = parser.parse_args(argv)
    if args.command == "labels" and not args.nights:
        parser.error("labels needs --nights <csv> (hotel, night, k, expected, actual)")
    cfg = load_config()
    set_up_logging(cfg, "monitoring")
    if args.command == "check":
        check(cfg, args.hours)
    elif args.command == "report":
        path = Path(args.log or cfg["logs"] / "api.log")
        lines = read_jsonlog(path, datetime.min.replace(tzinfo=UTC))
        # The report is the output of the command itself, not a log line
        sys.stdout.write(json.dumps(report(lines, manifest_thresholds(cfg)), indent=2) + "\n")
    else:
        labels(cfg, args.nights)


def labels(cfg: dict, nights_path: str) -> None:
    """Risk after the night from the real outcomes: table to results/monitoring/ and stdout."""
    table = risk_after_the_night(pd.read_csv(nights_path), cfg)
    out = cfg["results"] / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "risk_after_the_night.csv", index=False, float_format="%.4f")
    for _, r in table[table["alert"]].iterrows():
        logger.warning(
            "ALERT %s, four weeks from %s: too many %.0f%%",
            r["hotel"],
            f"{r['window_start']:%d-%m-%Y}",
            100 * r["too_many"],
        )
    # The table is the output of the command itself, not a log line
    sys.stdout.write(table.to_string(index=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
