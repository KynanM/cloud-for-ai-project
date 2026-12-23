# Development: install, test, train, repeat the research

For people who work on the code. The examples use `python`; take the Python from your venv.

## Install

```bash
python -m pip install --require-hashes -r requirements-dev.lock
```

| File | What | Who uses it |
|---|---|---|
| `requirements.txt` | part 2: train, evaluate, predict, and the tests of part 2 (`-r requirements-api.txt` + Matplotlib, pytest) | the lecturer: `pip install -r requirements.txt` |
| `requirements-api.txt` | the web service: what `src.serving.api` and `src.predict` need, without Matplotlib | the source of `requirements.lock` |
| `requirements.lock` | `requirements-api.txt` with all indirect packages, versions and hashes | the image |
| `requirements-dev.txt` | `-r requirements.txt` + MLflow, httpx, ruff, pytest-cov, the notebook | development |
| `requirements-dev.lock` | `requirements-dev.txt`, exact and with hashes | the CI, the README |

Matplotlib is not in the image: it would grow from 670 to 794 MB, and the API draws nothing. Every
direct version is fixed with `==`. To add a package: put it in the `.txt` file, then make both lock
files again (the same command is at the top of each lock file):

```bash
uv pip compile requirements-api.txt --universal --python-version 3.13 --generate-hashes -o requirements.lock
uv pip compile requirements-dev.txt --universal --python-version 3.13 --generate-hashes -o requirements-dev.lock
```

## Style and tests

```bash
python -m ruff check .
```

```bash
python -m ruff format --check .
```

```bash
python -m src.train
```

```bash
python -m pytest
```

Train **before** the tests. Without a model in `models/`, more than 40 tests are *skipped*: those of
the API, the job, the error behaviour and part of the monitoring. Pytest does not report that as an
error, so look at the last line: if it says `skipped`, something did not run.
`python -m pytest -rs` shows why.

The marker `slow` (in `pytest.ini`) sets apart the tests that train, use MLflow or the API, or start
the command line. `python -m pytest -m "not slow"` runs the rest in about 10 s.

`ruff format` also checks the code blocks in Markdown.

### Coverage

```bash
python -m pytest --cov=src --cov=benchmarks
```

Measured on 23 November 2026 (291 tests, after `python -m src.train`), as a share of the lines:

| Part | Coverage |
|---|---|
| core (`src/*.py`) | 68 % |
| `src/serving/` | 71 % |
| `src/research/` | 20 % |
| `benchmarks/` | 13 % |
| everything together | 40 % |

The core without the drawing functions and `src.evaluate` is higher: `nights.py`, `gates.py`,
`scope.py` and `release.py` are at 100 %, `train.py` at 92 %. The research and the benchmarks are
commands that make `results/` again; tests do not run them, but the evidence tests do check their
results (`tests/test_evidence_register.py`).

## Train and switch model

`python -m src.train` trains what is in `configs/default.yaml`, and only saves it if it passes the
gates ([model.md](model.md#the-gates-before-saving)). Switching model is one key:

```yaml
model:
  kind: boosting       # rule_of_thumb | logreg | boosting
features:
  use_country: false  # true: the country as PRT against the rest
```

`kind: rule_of_thumb` never passes the gates: it cannot beat itself. `--without-gates` saves anyway
and marks the model as not publishable; only for benchmarks.

## Repeat the research

> These commands are **not needed to get one advice**. They repeat the research and **overwrite files
> under `results/`**, which are committed and read by the evidence tests. Look at `git diff results/`
> after running them.

| Command | What | Writes |
|---|---|---|
| `python -m src.evaluate` | all models per hotel night, validation and test | `results/evaluation.csv`, `groups.csv`, `profit_curve.*`, `calibration.png` |
| `python -m src.research.audit` | filter waterfall, decision contract A against B, coverage | `results/audit/` |
| `python -m src.research.experiments` | the evidence behind every choice | `results/audit/` |
| `python -m src.research.robustness` | risk per hotel and month, bootstrap, rolling origin, complexity | `results/audit/`, `results/figures/` |
| `python -m src.research.business` | business scenarios, ROI, MAE against euros | `results/audit/`, `results/figures/` |
| `python -m src.serving.figures` | the figures of the software metric and the deployment | `results/figures/` |
| `python -m benchmarks.workloads` | the fixed workloads for the benchmarks | `benchmarks/workloads/*.csv` (not committed) and `results/software/workloads.json` |
| `python -m benchmarks.bench` | the software metric | `results/software/` |
| `python -m benchmarks.software_experiments e1` (or `e9`, `mode`, `artifact`, `models`) | software experiments with a decision rule fixed in advance | `results/software/` |
| `python -m benchmarks.replay` | every night of the test period through the API | `results/business/replay.csv` |

Every experiment has a hypothesis and a decision rule in `configs/experiments/<name>.yaml`, fixed
before running.

**Another machine, other decimals.** On Linux, logreg differs in the fourth decimal from the
committed figures (made on Windows). At two decimals, as in the text, there is no difference. Do not
commit such noise.

## How the figures in the text are checked

`tests/test_evidence_register.py` checks that the documents do not contradict the results:

- **the full comparison** (every MAE, euro and AUC) must be in `docs/model.md`, `rapport/rapport.md`
  and `docs/justification.md`;
- **anchored figures** (`docs/evidence_semantic.csv`): the number must come directly after the given
  words. That also catches a mix-up of City and Resort. The figures in the README are checked this
  way;
- **the register** (`docs/evidence_register.csv`): every figure with its source file.

English documents write a decimal point, the Dutch ones a decimal comma; the test knows which is
which.

If that test fails after a new measurement, the text no longer matches `results/`. Change the text,
not the test. If you rewrite a sentence with an anchored figure, change the anchor too.

## Logging

`src.train`, `src.predict`, `src.evaluate`, `src.research.audit` and `src.research.experiments` write
log lines (time, level, module, message) to the screen and to `logs/<command>.log`. That file keeps
growing, so you can look up later which model was saved with which figures. The folder is set in
`configs/default.yaml` (`logs`), the setup is in `src/logbook.py`. `logs/` is not committed.

| Level | When |
|---|---|
| INFO | the normal run: counts, scores, what was saved, the advice |
| WARNING | a category the model never saw; bookings out of scope |
| ERROR | just before every stop: a gate that failed, or input that does not match the schema |

## The notebook

`notebooks/01_exploratie.ipynb` is saved with its output, so you can read it without running it. To
run it again:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratie.ipynb
```

## What the CI does

On every push (`.github/workflows/ci.yml`):

1. install from `requirements-dev.lock`;
2. `ruff check` and `ruff format --check`;
3. `python -m src.train`, with the gates;
4. `pytest`;
5. the workloads `smoke` and `normal`, and the performance gate (`benchmarks.gate`).

The second job, `image`, builds the Docker image (smaller than 1 GB), starts it, and checks `/health`
and a 422 on an empty request. If both jobs are green on `main`, Render deploys (see
[deployment.md](deployment.md)).
