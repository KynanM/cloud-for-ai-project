# Architecture: a map of the code

**In one paragraph.** There are two separate paths. The *advice path* takes the bookings of one night
(as CSV or as an API request), checks them, predicts the probability of a cancellation per booking,
adds up those probabilities per hotel and returns the advice k. The *training path* learns a model
from the historical bookings, and only saves it if it passes all gates. Both paths use the same
config (`configs/default.yaml`) and the same rules for which bookings are valid and within scope.

## The advice path: from bookings to advice

```text
CSV file (src/predict.py)  or  API request (src/serving/api.py)
        |
        v
run_job()  in src/predict.py: the only place where the advice is computed
        |
        |-- 1. schema:    is the data valid?                     src/schema.py + src/data.py
        |-- 2. scope:     may this model judge these bookings?   src/scope.py
        |-- 3. predict:   probability of a cancellation per booking   model.predict_proba
        |-- 4. aggregate: add up the probabilities per hotel night    src/nights.py (per_night)
        |-- 5. advice:    the largest k with 80 % certainty      src/nights.py (with_advice)
        '-- 6. validate the advice itself                        src/schema.py (ADVICE)
        |
        v
advice per hotel + the excluded bookings with their reason  →  CSV or JSON
```

Each step is a phase in a `Timing` (`src/serving/timing.py`), which shows where the time goes. The
command line and the API both call `run_job()`, so they can never give different advice
(`tests/test_job.py`).

**Where to change something:**

| You want to ... | File |
|---|---|
| change a column or an allowed value | `src/schema.py` (the API follows automatically) |
| change an exclusion rule | `src/scope.py`, the limits in `configs/default.yaml` |
| change the certainty or the risk limit | `configs/default.yaml` (`advice`) |
| add a field to the API answer | `src/serving/api.py` |

## The training path: from historical data to a model

```text
data/hotel_bookings.csv
    -> validate and clean, make the label             src/data.py, src/schema.py, src/scope.py
    -> split on arrival date, with an embargo         src/train.py (limits, splits), src/folds.py
    -> learn on the training, measure on validation   src/train.py, src/baseline.py, src/features.py
    -> ML and policy gates on the validation          src/gates.py
    -> learn again on the retraining set, measure the test   src/train.py
    -> software gates (latency, model size)           src/gates.py
    -> save model + advice + manifest                 src/train.py, src/serving/manifest.py
```

All of it in `train.build_and_save()`. If one gate fails, nothing is saved.

**Why not `train_test_split`.** The template of lab 5 splits at random, with `stratify`. Here that
would leak the future into the training and spread exact copies over the split: logreg then reaches an
AUC of 0.756, and 0.627 with a split in time. That is why there are four parts by arrival date, with
an embargo: training (learning), validation (choosing, the gates), retraining (learning again until
just before the test) and test (measured once, only reported). Explanation and figures:
[model.md](model.md#the-split-in-time-by-arrival-date).

## Why these checks stay

They may look superfluous, but each one catches a different problem:

| Check | What it prevents |
|---|---|
| schema **and** scope | valid data is not yet data this model may judge (a Non Refund booking is valid, but out of scope) |
| split in time, with an embargo | that future outcomes leak into the training unnoticed |
| manifest with hashes (`src/serving/manifest.py`) | that a model, advice settings and config from different runs are used together |
| release gates (`src/gates.py`) | that a model is published that is worse than the rule of thumb, too slow, or too risky for one hotel |
| `src/features.py` as a separate module | a saved model refers to the functions in it by their module path; if they moved, the model would no longer load |
| two routes behind one `per_night()` | for one night (the advice) `per_night()` itself takes the economical route `_one_night`; over a period (the evaluation) `_all_nights` writes out every stay per night. The output is the same (tested), and experiment E9 measures the two routes side by side |

## Every file in one sentence

`src/` has three parts: the core of part 2 directly in `src/`, the research in `src/research/` and
part 3 in `src/serving/`. `src/features.py` stays where it is: a saved model refers to
`src.features`.

```text
src/                   core (part 2): read, check, train, evaluate, predict
  config.py            reads the config
  data.py              read, validate with readable errors, clean, derive the label
  dates.py             the arrival date from three columns, in one place
  schema.py            what input, training data and advice look like (Pandera), with the categories
  features.py          transformations inside the pipeline (fixed module path, see above)
  baseline.py          the rule of thumb of the revenue manager
  train.py             split, build the model, train, gates, save
  folds.py             the embargo of the split; train.py uses the same formula as rolling origin
  probabilities.py     predict_probabilities(): from model and bookings to probabilities, for training and predicting
  nights.py            from probabilities per booking to advice k per hotel night, and the euros
  evaluate.py          all models side by side, per hotel night
  figures.py           the charts of part 2 and of the research; evaluate.py draws with it
  predict.py           load the model, check the manifest, run_job(), the command line
  scope.py             the scope of the model; data.clean() and predict.py share that limit
  logbook.py           logging to the screen and to logs/<command>.log, for every command
  gates.py             the release gates: ML, policy per hotel, software; train.py stops on them

src/research/          research and justification (extra, not required for part 2)
  audit.py             filter waterfall, decision contract A against B, coverage per night
  experiments.py       comparisons, loss calculation, segments, threshold, sensitivity
  robustness.py        risk per hotel and month, block bootstrap, rolling origin, complexity
  business.py          business stress test, ROI estimate, relation between MAE and euros

src/serving/           serving and operating (part 3)
  api.py               POST /advice, POST /probabilities, GET /health (FastAPI)
  figures.py           the figures of the software metric and the deployment
  manifest.py          ties model, advice, config and data to one run
  timing.py            time per phase and peak memory of one advice job
  monitoring.py        drift per request, risk after the night, alarms
  registry.py          MLflow: one run per model, the chosen model as a version with alias champion
  tracking.py          experiments in MLflow, with a required decision rule
  release.py           what src.train prepares for part 3: software gate and manifest
```

The core uses three modules from `src/serving/`: `train.py` calls `release` and `manifest` (software
gate, manifest, drift reference), `predict.py` uses `manifest` and `timing`. That prepares part 3; to
read part 2 you do not have to open them.

The research modules go further than the assignment of part 2 asks ("an ML solution in a structured
repo, with data exploration and at least two models"), and `InfoVak.txt` says that choosing models,
comparing architectures and tuning hyperparameters is not the work of this course. They are here to
justify the choices (bootstrap, rolling origin, complexity ladder, calibration); you do not need them
to assess part 2. The core is about 2,700 lines, `src/research/` 2,600 and `src/serving/` 1,300.

### The rest of the repository

```text
configs/default.yaml   paths, horizon, cleaning, features, split, rule of thumb, advice,
                       risk limit, gates, model. No code
configs/benchmark.yaml the software metric and its limits, fixed before the first measurement
configs/experiments/   hypothesis and decision rule per experiment, fixed before running
configs/README.md      which config belongs to which command

benchmarks/            workloads, the software metric, software experiments, error behaviour,
                       container measurements, load test, batch job, costs, replay, CI gate
tests/                 one test file per subject; test_system.py takes the whole path
data/                  hotel_bookings.csv (the export), new_bookings.csv (example input)
notebooks/             01_exploratie.ipynb: the exploration behind the choices
results/               all measured results, committed: the evidence behind the figures in the text
docs/                  the documentation (see the README for pointers)
rapport/               the reports of part 2 and part 3
Dockerfile, compose.yaml, infra/nginx.conf, .github/workflows/   the deployment
models/, logs/         made by src.train and the commands. Not committed
```

## The deployment in one picture

Locally everything runs as a compose stack on the desktop; for the public URL, Render builds the same
Dockerfile from GitHub and trains the model during the build. Details: [deployment.md](deployment.md).
The choice and its reasons: [adr/0001-waar-het-draait.md](adr/0001-waar-het-draait.md).

```mermaid
flowchart LR
  subgraph HOTEL["Hotel"]
    EXPORT["export of active bookings<br/>(every morning)"]
    RM["revenue manager<br/>decides"]
  end

  subgraph LOCAL["Desktop: docker compose"]
    API["api ×N<br/>FastAPI, 0.5 vCPU / 512 MB<br/>POST /advice"]
    JOB["advice job<br/>python -m src.predict<br/>(profile job)"]
    NGINX["nginx<br/>(profile scale)"]
    MLF["MLflow (local)<br/>experiments + registry"]
    LOGS[("logs/api.log<br/>JSON per request")]
    MON["src.serving.monitoring<br/>drift, risk, alerts"]
  end

  subgraph BUILD["Build and publish"]
    TRAIN["src.train<br/>gates: ML, policy, software"]
    PUB["src.serving.registry<br/>one run per model, alias champion"]
    CI["GitHub Actions<br/>ruff, pytest, performance gate, docker"]
  end

  RENDER["Render<br/>(public URL)"]

  EXPORT -->|JSON| NGINX --> API
  EXPORT -->|CSV| JOB
  API -->|advice k + excluded| RM
  JOB -->|output/advice.csv| RM
  API --> LOGS --> MON
  TRAIN --> MLF
  TRAIN --> PUB --> MLF
  CI -->|after green checks| RENDER
  EXPORT -.->|HTTPS| RENDER
```

The software metric itself was measured on 1 vCPU / 1 GiB (`configs/benchmark.yaml`); compose limits
the local API to 0.5 vCPU / 512 MB, the smallest combination that stays within the limit.

## Parts

| Part | Code | Runs as | Evidence |
|---|---|---|---|
| Advice (core) | `run_job()` in `src/predict.py` | shared by API and batch | `tests/test_job.py` |
| API | `src/serving/api.py` | `uvicorn`, in the image (`Dockerfile`) | `tests/test_api.py`, `error_behaviour.csv` |
| Nightly batch | `.github/workflows/nightly.yml` | GitHub Actions, scheduled every night, or by hand | `advice.csv` with each run |
| Batch job in a container | `src/predict.py` | `docker compose --profile job run --rm advice-job <csv> --night ... --as-of ... --output output/advice.csv` | `results/serving/batchjob.csv` |
| Scaling | `infra/nginx.conf` | `docker compose --profile scale up -d --scale api=4` | `results/serving/load.csv` |
| Experiments and registry | `src/serving/tracking.py`, `src/serving/registry.py` | MLflow (local SQLite) | `results/runs.csv` |
| Release gates | `src/gates.py` | in `src.train`, before saving | `models/manifest.json`, `tests/test_gates.py` |
| Monitoring | `src/serving/monitoring.py` | after the daily batch: `python -m src.serving.monitoring check` | `tests/test_monitoring.py`, `results/monitoring/` |
| CI and deploy | `.github/workflows/ci.yml` | GitHub Actions, then Render | — |

## The nightly batch

`.github/workflows/nightly.yml` is scheduled every night at 03:17 UTC on GitHub Actions: train, calculate the
advice with `src.predict`, and keep `advice.csv` for 90 days with the run. The input is the example
export, because the dataset stops in 2017. A hotel replaces it by the export of that night. Why it is
set up this way: [defense.md](defense.md#batch-one-night-at-a-time).
