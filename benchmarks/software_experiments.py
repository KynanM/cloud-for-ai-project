"""De software-experimenten van fase 1, elk met een vooraf vastgelegde beslisregel.

python -m benchmarks.software_experiments e1          # dubbele inference (taak 1.5)
python -m benchmarks.software_experiments e9          # één-nachtaggregatie (taak 1.6)
python -m benchmarks.software_experiments modus       # batch, online, model per verzoek (1.7)
python -m benchmarks.software_experiments artefact    # compressie en threads (1.8)
python -m benchmarks.software_experiments modellen    # de drie modellen (1.9)

Beschrijving en beslisregel: configs/experiments/<naam>.yaml. Uitvoer: results/software/ en
een MLflow-run per variant (src/serving/tracking.py).
"""

import os
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent.parent
# Windows-console: tabellen met é, ë en → zonder UnicodeEncodeError
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
_BENCH = yaml.safe_load((PROJECT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
for _key, _value in _BENCH["infrastructure"]["threads"].items():
    os.environ.setdefault(_key, str(_value))

import json  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import tracemalloc  # noqa: E402
from functools import partial  # noqa: E402
from unittest import mock  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmarks.bench import bench_config, bootstrap_p95, workloads  # noqa: E402
from src import (  # noqa: E402
    nights,  # noqa: E402
    schema,
)
from src.config import load_config  # noqa: E402
from src.data import load_data, prepare, stop_on_error, validate  # noqa: E402
from src.nights import _all_nights, _one_night  # noqa: E402
from src.predict import (  # noqa: E402
    advise,
    advise_from_probabilities,
    load_advice,
    load_model,
    predict_probabilities,
    run_job,
)
from src.serving.tracking import experimentrun, load_experiment, log_metrics, log_table  # noqa: E402
from src.train import build_pipeline, features_and_label, splits  # noqa: E402

OUT = PROJECT / "results" / "software"


def times(function, warmup: int, measured: int) -> np.ndarray:
    """Draai `function` om op te warmen, en meet daarna `measured` keer (ms)."""
    for _ in range(warmup):
        function()
    out = np.empty(measured)
    for i in range(measured):
        start = time.perf_counter_ns()
        function()
        out[i] = (time.perf_counter_ns() - start) / 1e6
    return out


def stats(x: np.ndarray) -> dict:
    """p50, p95 met interval en max van een reeks tijden."""
    low, high = bootstrap_p95(x)
    return {
        "n": len(x),
        "p50_ms": float(np.percentile(x, 50)),
        "p95_ms": float(np.percentile(x, 95)),
        "p95_low": low,
        "p95_high": high,
        "max_ms": float(x.max()),
    }


def difference_p50(basis: np.ndarray, variant: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """95 %-bootstrapinterval van het verschil in mediaan (variant − basis), in ms."""
    rng = np.random.default_rng(seed)
    b = basis[rng.integers(0, len(basis), size=(2000, len(basis)))]
    v = variant[rng.integers(0, len(variant), size=(2000, len(variant)))]
    d = np.median(v, axis=1) - np.median(b, axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def components(kind: str = "boosting"):
    """Config, model en adviesinstellingen van het benchmarkmodel."""
    cfg = load_config(bench_config(kind))
    return cfg, load_model(cfg["model"]["path"]), load_advice(cfg["model"]["advice_path"])


def read(workload_file: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
    """De boekingen en de adviesnacht van een workload."""
    return pd.read_csv(PROJECT / workload_file["file"]), pd.Timestamp(workload_file["night"])


def write(table: pd.DataFrame, name: str) -> Path:
    """Schrijf een tabel naar results/software/ en toon ze."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    table.to_csv(path, index=False, float_format="%.4f")
    sys.stdout.write(table.to_string(index=False) + "\n")
    return path


# ---------------------------------------------------------------------------------- E1


def old_path(df, model, settings, cfg, night):
    """Wat src.predict.main() deed tot commit 7328dda: voorspellen, en in advise() opnieuw."""
    df = validate(df, schema.INPUT_DATA)
    probabilities = predict_probabilities(
        model, df, cfg
    )  # main() logde hiermee het gemiddelde en de som
    del probabilities
    return advise(model, settings, df, cfg, night)


def new_path(df, model, settings, cfg, night):
    """De route van na E1: één keer voorspellen, dan het advies uit de kansen."""
    df = validate(df, schema.INPUT_DATA)
    probabilities = predict_probabilities(model, df, cfg)
    return advise_from_probabilities(probabilities, settings, df, cfg, night)


def e1() -> pd.DataFrame:
    """E1: kost twee keer voorspellen (vóór commit 7328dda) meetbaar tijd?"""
    exp = load_experiment("e1_double_inference")
    cfg, model, settings = components()
    h = exp["repetitions"]
    rows = []
    for name in exp["workloads"]:
        df, night = read(workloads()[name])
        a = old_path(df, model, settings, cfg, night)
        b = new_path(df, model, settings, cfg, night)
        pd.testing.assert_frame_equal(a, b)  # ML en business: identiek
        old = times(partial(old_path, df, model, settings, cfg, night), h["warmup"], h["measured"])
        new = times(partial(new_path, df, model, settings, cfg, night), h["warmup"], h["measured"])
        low, high = difference_p50(old, new)
        for variant, x in [("oud: twee keer voorspellen", old), ("nieuw: één keer", new)]:
            rows.append({"workload": name, "n_bookings": len(df), "variant": variant, **stats(x)})
        rows[-1].update(
            {
                "delta_p50_ms": rows[-1]["p50_ms"] - rows[-2]["p50_ms"],
                "delta_p50_low": low,
                "delta_p50_high": high,
                "delta_p50_pct": 100 * (rows[-1]["p50_ms"] / rows[-2]["p50_ms"] - 1),
                "output_identical": True,
            }
        )
    table = pd.DataFrame(rows)
    path = write(table, "e1_double_inference.csv")
    for variant, group in table.groupby("variant", sort=False):
        with experimentrun("e1_double_inference", variant, exp, cfg):
            normal = group[group["workload"] == "normal"].iloc[0]
            log_metrics(
                {
                    "software.p50_ms": normal["p50_ms"],
                    "software.p95_ms": normal["p95_ms"],
                    "ml.output_identical": 1.0,
                    "software.delta_p50_pct": normal.get("delta_p50_pct", 0.0),
                }
            )
            log_table(group, path.name)
    return table


# ---------------------------------------------------------------------------------- E9


def memory_peak_mb(function) -> float:
    """De geheugenpiek van één aanroep van `function`, in MB (tracemalloc)."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 2**20


def copy_job(df, model, settings, cfg, night):
    """Eén adviesjob op een kopie van de boekingen, met as_of volgens contract A."""
    as_of = night - pd.Timedelta(days=cfg["label"]["horizon_days"])
    return run_job(df.copy(), model, settings, cfg, night, as_of=as_of)


def roll_out(df, probabilities, cfg, night):
    """De aggregatie van vóór E9 (elk verblijf uitrollen), met de vorm van _one_night(), zodat
    ze die in run_job() kan vervangen."""
    return _all_nights(df, probabilities, cfg, begin=night, end=night)


def core_with(route, job, h) -> np.ndarray:
    """Meet `job` (een volledige run_job) met `route` als aggregatie.

    run_job() telt via nachten.per_night(), dat voor één nacht nachten._one_night aanroept;
    die naam wordt hier vervangen door een spion rond `route`. De teller bewijst dat elke run
    echt over `route` liep. Vroeger patchte E9 een naam die run_job() niet meer gebruikte:
    dan meten beide varianten stil dezelfde code.
    """
    spy = mock.Mock(wraps=route)
    with mock.patch.object(nights, "_one_night", spy):
        x = times(job, h["warmup"], h["measured"])
    assert spy.call_count == h["warmup"] + h["measured"], "de aggregatie werd niet vervangen"
    return x


def e9_workload(name: str, cfg: dict, model, settings: dict, h: dict) -> list[dict]:
    """E9 op één workload: aggregatie en hele kern, met elk van de twee routes."""
    workload_file = workloads()[name]
    df, night = read(workload_file)
    probabilities = predict_probabilities(model, df, cfg)
    a = _all_nights(df, probabilities, cfg, begin=night, end=night)
    b = _one_night(df, probabilities, cfg, night)
    pd.testing.assert_frame_equal(a, b)
    # De variantnamen blijven die van de meting in results/software/e9_aggregation.csv
    variants = {
        "per_night (roll_out)": partial(roll_out, df, probabilities, cfg, night),
        "per_night_single": partial(_one_night, df, probabilities, cfg, night),
    }
    job = partial(copy_job, df, model, settings, cfg, night)
    core = {
        "per_night (roll_out)": core_with(roll_out, job, h),
        "per_night_single": core_with(_one_night, job, h),
    }
    rows = []
    for variant, function in variants.items():
        x = times(function, h["warmup"], h["measured"])
        k = core[variant]
        rows.append(
            {
                "workload": name,
                "n_bookings": workload_file["n_bookings"],
                "n_booking_nights": workload_file["n_booking_nights"],
                "variant": variant,
                "aggregation_p50_ms": float(np.percentile(x, 50)),
                "aggregation_p95_ms": float(np.percentile(x, 95)),
                "aggregation_peak_mb": memory_peak_mb(function),
                "core_p50_ms": float(np.percentile(k, 50)),
                "core_p95_ms": float(np.percentile(k, 95)),
                "output_identical": True,
            }
        )
    return rows


def e9_decision(table: pd.DataFrame) -> pd.DataFrame:
    """Verschil met roll_out per workload, en het besluit volgens de beslisregel van E9."""
    basis = table[table["variant"] == "per_night (roll_out)"].set_index("workload")
    alt = table[table["variant"] == "per_night_single"].set_index("workload")
    table["core_p95_delta_pct"] = table.apply(
        lambda r: 100 * (r["core_p95_ms"] / basis.loc[r["workload"], "core_p95_ms"] - 1), axis=1
    )
    table["peak_delta_pct"] = table.apply(
        lambda r: (
            100 * (r["aggregation_peak_mb"] / basis.loc[r["workload"], "aggregation_peak_mb"] - 1)
        ),
        axis=1,
    )
    normal = alt.loc["normal"]
    faster = 100 * (1 - normal["core_p95_ms"] / basis.loc["normal", "core_p95_ms"])
    leaner = 100 * (1 - normal["aggregation_peak_mb"] / basis.loc["normal", "aggregation_peak_mb"])
    decision = "overnemen" if faster >= 10 or leaner >= 20 else "reject"
    table["decision"] = decision
    sys.stdout.write(
        f"normaal: kern p95 {faster:.1f} % sneller,"
        f" geheugenpiek {leaner:.1f} % lager → {decision}\n"
    )
    return table


def e9() -> pd.DataFrame:
    """E9: één nacht aggregeren zonder elk verblijf uit te rollen; scheelt dat tijd of geheugen?"""
    exp = load_experiment("e9_aggregation")
    cfg, model, settings = components()
    h = exp["repetitions"]
    rows = []
    for name in exp["workloads"]:
        rows += e9_workload(name, cfg, model, settings, h)
    table = e9_decision(pd.DataFrame(rows))
    decision = table["decision"].iloc[0]
    path = write(table, "e9_aggregation.csv")
    for variant, group in table.groupby("variant", sort=False):
        with experimentrun("e9_aggregation", variant, exp, cfg, decision=decision):
            row = group[group["workload"] == "normal"].iloc[0]
            log_metrics(
                {
                    "software.core_p95_ms": row["core_p95_ms"],
                    "software.aggregation_p95_ms": row["aggregation_p95_ms"],
                    "software.aggregation_peak_mb": row["aggregation_peak_mb"],
                    "ml.output_identical": 1.0,
                }
            )
            log_table(group, path.name)
    return table


# ---------------------------------------------------------------------------------- modus


def mode_batch(df, model, settings, cfg, night):
    """Batch: één adviesjob voor alle boekingen samen."""
    return copy_job(df, model, settings, cfg, night).advice


def mode_online(df, model, settings, cfg, night, load: bool):
    """Online: elk verzoek valideert en voorspelt één boeking, eventueel met het model opnieuw
    geladen; daarna het advies uit alle kansen."""
    probabilities = np.empty(len(df))
    for i in range(len(df)):
        row = validate(df.iloc[[i]], schema.INPUT_DATA)  # elk verzoek valideert zijn invoer
        m = load_model(cfg["model"]["path"]) if load else model
        probabilities[i] = predict_probabilities(m, row, cfg)[0]
    return advise_from_probabilities(probabilities, settings, df, cfg, night)


def mode_row(variant: str, function, n: int, number: int) -> dict:
    """Meet één werkwijze: p50, p95 en CPU per herhaling, tegen de SLO."""
    cpu0 = time.process_time()
    x = times(function, 1, n)
    cpu = (time.process_time() - cpu0) / (n + 1)
    return {
        "variant": variant,
        "n_bookings": number,
        "repetitions": n,
        "p50_ms": float(np.percentile(x, 50)),
        "p95_ms": float(np.percentile(x, 95)),
        "cpu_s": cpu,
        "within_slo": bool(np.percentile(x, 95) <= _BENCH["slo"]["normal"]["p95_latency_ms"]),
    }


def mode() -> pd.DataFrame:
    """Batch, online, of online met het model per verzoek laden (les 07 p. 7-8)?"""
    exp = load_experiment("mode")
    cfg, model, settings = components()
    df, night = read(workloads()["normal"])
    h = exp["repetitions"]
    batch = partial(mode_batch, df, model, settings, cfg, night)
    online = partial(mode_online, df, model, settings, cfg, night, False)
    online_load = partial(mode_online, df, model, settings, cfg, night, True)
    reference = batch()
    pd.testing.assert_frame_equal(online(), reference)  # ML: k identiek
    variants = [
        ("batch: één aanroep", batch, h["batch"]),
        ("online: één aanroep per boeking", online, h["online"]),
        ("online, model laden per verzoek", online_load, h["online_load"]),
    ]
    table = pd.DataFrame([mode_row(v, f, n, len(df)) for v, f, n in variants])
    table["keer_slower_dan_batch"] = table["p50_ms"] / table["p50_ms"].iloc[0]
    path = write(table, "mode.csv")
    for _, row in table.iterrows():
        with experimentrun("mode", row["variant"], exp, cfg):
            log_metrics(
                {
                    "software.p50_ms": row["p50_ms"],
                    "software.p95_ms": row["p95_ms"],
                    "software.cpu_s": row["cpu_s"],
                }
            )
            log_table(table, path.name)
    return table


# ---------------------------------------------------------------------------------- artefact

LOAD = (
    "import sys, time; t = time.perf_counter(); import joblib; m = joblib.load(r'{pad}');"
    " sys.stdout.write(str((time.perf_counter() - t) * 1000))"
)


def compression_rows(model, df: pd.DataFrame, cfg: dict) -> list[dict]:
    """Per compressieniveau: grootte en laadtijd in een vers proces, met identieke kansen."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for level in (0, 3, 9):
            path = Path(tmp) / f"model_{level}.joblib"
            joblib.dump(model, path, compress=level)
            reload = joblib.load(path)
            np.testing.assert_array_equal(
                predict_probabilities(reload, df, cfg), predict_probabilities(model, df, cfg)
            )
            load_times = []
            for _ in range(_BENCH["repetitions"]["fresh_process"]):
                out = subprocess.run(
                    [sys.executable, "-c", LOAD.format(path=path)],
                    capture_output=True,
                    text=True,
                    check=True,
                    cwd=PROJECT,
                )
                load_times.append(float(out.stdout.strip()))
            x = np.array(load_times)
            rows.append(
                {
                    "variant": f"compress={level}",
                    "size_kb": path.stat().st_size / 1024,
                    "load_p50_ms": float(np.percentile(x, 50)),
                    "load_p95_ms": float(np.percentile(x, 95)),
                }
            )
    return rows


def thread_row(threads: str) -> dict:
    """De kern op de normale workload met zoveel rekenthreads (een aparte benchmarksessie)."""
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
    }
    session = f"artifact_threads_{threads}"
    command = [sys.executable, "-m", "benchmarks.bench", "--targets", "core"]
    command += ["--workloads", "normal", "--models", "boosting", "--session", session]
    command += ["--warmup", "5", "--measured", "30"]
    subprocess.run(command, cwd=PROJECT, env=environment, check=True, capture_output=True)
    raw = pd.read_csv(OUT / "raw_runs.csv", low_memory=False)
    group = raw[raw["session"] == session]
    return {
        "variant": f"OMP_NUM_THREADS={threads}",
        "core_p50_ms": float(group["latency_ms"].median()),
        "core_p95_ms": float(np.percentile(group["latency_ms"], 95)),
        "predict_p50_ms": float(group["phase_predict_ms"].median()),
        "share_predict": float(group["phase_predict_ms"].median() / group["latency_ms"].median()),
    }


def artifact() -> pd.DataFrame:
    """Taak 1.8: compressie van het modelbestand en het aantal rekenthreads."""
    exp = load_experiment("artifact")
    cfg, model, settings = components()
    df, night = read(workloads()["normal"])
    rows = compression_rows(model, df, cfg) + [thread_row(t) for t in ("1", "2", "4")]
    table = pd.DataFrame(rows)
    path = write(table, "artifact.csv")
    for _, row in table.iterrows():
        with experimentrun("artifact", row["variant"], exp, cfg):
            log_metrics({f"software.{k}": v for k, v in row.items() if k != "variant"})
            log_table(table, path.name)
    return table


# ---------------------------------------------------------------------------------- modellen


def models_session() -> pd.DataFrame:
    """Meet kern en opdrachtregel voor de drie modellen in één nieuwe benchmarksessie.

    Eén sessie per run: een afgebroken run mag niet meetellen met een nieuwe.
    """
    session = f"software_models_{time.strftime('%Y%m%dT%H%M%S')}"
    command = [sys.executable, "-m", "benchmarks.bench", "--targets", "core,cli"]
    command += ["--workloads", "normal", "--models", "rule_of_thumb,logreg,boosting"]
    subprocess.run([*command, "--session", session], cwd=PROJECT, check=True)
    summary = pd.read_csv(OUT / "summary.csv")
    return summary[summary["session"] == session]


def models_row(kind: str, name: str, df, evaluation, summary) -> dict:
    """Eén model: MAE en euro's (validatie), latency (kern, opdrachtregel), grootte, leertijd."""
    cfg = load_config(bench_config(kind))
    X, y = features_and_label(splits(df, cfg)["retraining"], cfg)
    fit_times = []
    for _ in range(10):
        start = time.perf_counter()
        build_pipeline(cfg).fit(X, y)
        fit_times.append(time.perf_counter() - start)
    val = evaluation[
        (evaluation["period"] == "validation")
        & (evaluation["model"] == name)
        & (evaluation["hotel"] == "both")
    ].iloc[0]
    from_model = summary[summary["model"] == kind]
    core = from_model[from_model["target"] == "core"].iloc[0]
    cli = from_model[from_model["target"] == "cli"].iloc[0]
    return {
        "model": kind,
        "mae_validation": val["mae"],
        "euro_per_full_night_validation": val["euro_per_full_night"],
        "core_p50_ms": core["p50_ms"],
        "core_p95_ms": core["p95_ms"],
        "core_p95_low": core["p95_low"],
        "core_p95_high": core["p95_high"],
        "cli_p50_ms": cli["p50_ms"],
        "cli_p95_ms": cli["p95_ms"],
        "peak_rss_mb_cli": cli["peak_rss_mb"],
        "model_kb": Path(cfg["model"]["path"]).stat().st_size / 1024,
        "fit_time_s_median": float(np.median(fit_times)),
        "within_slo": bool(core["p95_ms"] <= _BENCH["slo"]["normal"]["p95_latency_ms"]),
    }


def models() -> pd.DataFrame:
    """Taak 1.9 (les 06 p. 22, "is 1 % het waard?"): de drie modellen op ML én software."""
    exp = load_experiment("software_models")
    basis = load_config()
    df = prepare(load_data(basis["data"]["path"]), basis)
    evaluation = pd.read_csv(PROJECT / "results" / "evaluation.csv")
    names = {
        "rule_of_thumb": "rule_of_thumb",
        "logreg": "logreg without country",
        "boosting": "boosting without country",
    }
    summary = models_session()
    table = pd.DataFrame(
        [models_row(kind, name, df, evaluation, summary) for kind, name in names.items()]
    )
    within = table[table["within_slo"]]
    chosen = within.sort_values("mae_validation").iloc[0]["model"] if len(within) else "no"
    table["chosen"] = table["model"] == chosen
    path = write(table, "software_models.csv")
    for _, row in table.iterrows():
        cfg = load_config(bench_config(row["model"]))
        with experimentrun("software_models", row["model"], exp, cfg, chosen=chosen):
            log_metrics(
                {
                    "ml.mae_validation": row["mae_validation"],
                    "business.euro_per_full_night": row["euro_per_full_night_validation"],
                    "software.core_p95_ms": row["core_p95_ms"],
                    "software.cli_p95_ms": row["cli_p95_ms"],
                    "software.model_kb": row["model_kb"],
                    "software.fit_time_s": row["fit_time_s_median"],
                }
            )
            log_table(table, path.name)
    return table


EXPERIMENTS = {"e1": e1, "e9": e9, "mode": mode, "artifact": artifact, "models": models}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        raise SystemExit(f"python -m benchmarks.software_experiments {{{','.join(EXPERIMENTS)}}}")
    with stop_on_error():
        EXPERIMENTS[sys.argv[1]]()
    sys.stdout.write(json.dumps({"ready": sys.argv[1]}) + "\n")
