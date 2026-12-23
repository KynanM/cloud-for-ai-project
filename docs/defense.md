# Defense: what I built and why

One block per choice: what, why, the alternative, the price, what I would do differently now, and
where it is in the code. Update this file in the same pull request as the change.

## How the repository is organised

It follows the structure of lesson 5: `src/`, `tests/`, `configs/`, `data/`, `README.md`.

| Part | The question it answers | Belongs to |
|---|---|---|
| `src/*.py` | How many extra rooms may the hotel sell? | part 2, the core |
| `src/serving/` | How does someone call it, and does it still work well? | part 3 |
| `src/research/` | Why this model and these settings? | my own extension |
| `benchmarks/` | How fast is it, and what breaks first? | figures for the report |

**Why separate?** The API does not need the research. You can read the core without opening the
rest, and change the research without touching the service.

**One exception.** `src/train.py` uses two modules from `src/serving/`: training also measures
latency and stores the distributions that drift is compared with later.

### The path of an advice

1. `src/schema.py`: is the data valid?
2. `src/scope.py`: may this model judge these bookings?
3. `src/probabilities.py`: how likely is each booking to be cancelled?
4. `src/nights.py`: add up the probabilities per night and determine k.

`run_job()` in `src/predict.py` runs these steps. The API and the command line both call that
one function, so they always give the same advice.

### The path of a model

1. `src/data.py`: read, clean, derive the label.
2. `src/train.py`: split in time, train, measure.
3. `src/gates.py`: is it better than the rule of thumb, safe enough and fast enough? If not,
   nothing is saved.

## Render, built from GitHub

- **What:** Render builds the `Dockerfile` from this repository and runs it in Frankfurt.
- **Why:** it is free, needs no credit card, and it is the route of lessons 9 and 10. Render waits
  for the GitHub checks, so a red workflow stops a deploy.
- **Alternatives:** Hugging Face, my plan in part 1, now asks for a paid subscription for a Docker
  Space (lesson 9). An image from Docker Hub does not redeploy automatically on Render.
- **Price:** a free instance sleeps after 15 minutes, and waking up takes about a minute.
- **What I would do differently now:** *to fill in*
- **Where:** `Dockerfile`, `.github/workflows/ci.yml`, `docs/deployment.md`

## The model is trained during the Docker build

- **What:** the build runs `python -m src.train`. The model is not in git.
- **Why:** Render gets the repository but no model (lab 9, part 5). If the model misses a quality
  gate, the build fails and the previous version stays live.
- **Alternative:** publish through MLflow. Render cannot reach the MLflow database on my computer,
  and a database inside the build disappears after every build.
- **Price:** the live model is a retraining, not the exact file I evaluated. The commit in `/health`
  shows which code trained it.
- **Threads:** the build uses one thread, just like the running API. The first deploy on Render
  failed on the latency gate: p95 2,675 ms with a limit of 1,000 ms (Render build log, 2026-12-22).
  The build stage had no thread limit, so it did not measure the setup that runs live.
- **What I would do differently now:** *to fill in*
- **Where:** the build stage in `Dockerfile`, `health()` in `src/serving/api.py`

## A red workflow stops a deploy

- **What:** Render deploys `main` only after the jobs `test` and `image` are green.
- **Proof:** in pull request 19 I removed, on purpose, the rule that a request holds at least one
  booking. An empty list then gave a 500 instead of a 422. Two tests and the smoke test of the image
  failed, so the mistake was stopped twice.
- **Alternative:** deploy at every push. That is faster, but this mistake would have been live.
- **Price:** a change is live a few minutes later, and a failing test also blocks an urgent fix.
- **What I would do differently now:** *to fill in*
- **Where:** `.github/workflows/ci.yml`, and Auto-Deploy "After CI Checks Pass" on Render

## The live URL can be tried without a manual

- **What:** `/` goes to `/docs`, and `/docs` fills in a request that returns an advice: three
  bookings, two of guests who cancelled before, give k = 1. Stays of more than 365 week or weekend nights and nights
  outside 2015 to 2100 give a 422.
- **Why:** the bare URL gave a 404, and the default values of `/docs` gave a 422, because a lead time
  of 0 is outside the model. A stay of 1,000 billion nights or a night in the year 1 gave a 500,
  because the date arithmetic overflowed. That is a mistake of the caller, so it needs a 422.
- **Alternative:** catch the overflow where it happens. A bound per field is simpler, and the answer
  names the field that is wrong.
- **Price:** the limits are choices. The longest stay in the training data has 50 week nights, so 365
  refuses no real booking.
- **What I would do differently now:** *to fill in*
- **Where:** `MAX_STAY` in `src/schema.py`; `EXAMPLE_ADVICE`, `AdviceRequest` and `root()` in
  `src/serving/api.py`; tested in `tests/test_api.py`

## Every prediction is logged with its full input

- **What:** the API writes one JSON line per booking: all input fields, the probability, the latency
  of the request, the training run and the commit. One extra line per request holds the advice k.
- **Why:** the assignment asks for input, prediction, latency and model version. Later, when the real
  cancellations are known, each prediction can be compared with its outcome.
- **Alternative:** only a summary per request, as I had before. That is shorter, but you cannot see
  afterwards which booking got which probability.
- **Price:** a normal request holds 358 bookings, so 358 lines of about 900 characters. In a local
  test that took about 10 to 25 ms per request, on top of the reported latency. Render keeps at
  most 6,000 lines per minute (render.com/docs/logging): about 16 of these requests per minute.
- **Not logged:** excluded bookings get no prediction, so only their number and reason are logged.
  The fields hold no names or contact details.
- **Where the log lives:** the file on Render disappears at every deploy, restart or sleep. The same
  lines go to the console, which Render shows under Logs.
- **What I would do differently now:** *to fill in*
- **Where:** `log_predictions()` in `src/serving/api.py`, tested in `tests/test_monitoring.py`

## Monitoring is measured from the log of the service

- **What:** `report` turns the log into the figures the assignment asks for: count, median and p95 of
  the latency, distribution of the predictions, and drift.
- **Why from the log:** it shows what really happened on Render, not what a separate test measured.
  The latency is that of the API itself; `benchmarks/live.py` also shows what the caller sees.
- **Drift:** PSI per column against the training data. The usual limit of 0.2 does not work here: the
  bookings of one normal night already score 0.59 on price. So each column has its own threshold,
  1.5 times the highest value of a normal night in the validation period.
- **Proof that it works:** `benchmarks/live.py` sends one request with the price per stay instead of
  per night. The schema accepts it, the drift check must flag it.
- **What can only be measured later:** the MAE per hotel-night. The advice is given 30 days before
  the night, so the real number of cancellations is known at least 30 days later.
- **What I would do differently now:** *to fill in*
- **Where:** `report()` and `drift_thresholds()` in `src/serving/monitoring.py`

## The live service breaks on latency first

- **What:** one normal night of 358 bookings, sent by 1, 2, 4 and 8 callers at once.
- **Result on Render (2026-12-23):** no errors, but about one advice per second, however many callers
  there are. The p95 inside the service goes from 552 ms with one caller to 2,374 ms with four. So
  the processor is the bottleneck: the free instance has 0.1 CPU (lab 9).
- **Is the limit of 1,000 ms met?** From bookings to advice, the definition in the report of part 2:
  yes, p95 575 ms. From request to response, the definition in `configs/benchmark.yaml`: no, p95
  1,282 ms. That limit was set for a machine with 1 CPU, before the first measurement, so I did not
  move it afterwards.
- **Where the time goes:** 396 of the 989 ms is the service itself: checking the input (151 ms),
  predicting (103 ms) and adding up per night (94 ms). The rest is outside that clock, and
  the network is a small part of it (`/health` answers in 46 ms). It is probably reading the JSON
  and writing one log line per booking. I did not measure those two separately.
- **Solution when it gets busy:** a faster instance, or several next to each other. The free plan
  allows one.
- **What I would do differently now:** *to fill in*
- **Where:** `benchmarks/live_load.py`, `results/serving/live_load.csv`

## MLflow compares the models and keeps the chosen one

- **What:** `python -m src.serving.registry` makes one MLflow run per model (rule of thumb, logistic
  regression, boosting) with settings, MAE, AUC and commit. The chosen model becomes a new version in
  the registry. If all gates passed, that version gets the alias `champion`.
- **Why:** you see the three models side by side, and each version points to the code that made it.
  I also need MLflow for Deep Learning, so I use its standard functions.
- **Alternative:** my own publishing layer, as I had before. It copied files that MLflow can store
  itself, and MLflow could not load the result. This module replaces it, together with the MLflow
  server in `compose.yaml` and the setting `OVERBOOKING_MODEL_DIR`.
- **Price:** the registry is on my computer. The model on Render is a retraining of the same code, so
  the commit is the link between the two.
- **What I would do differently now:** *to fill in*
- **Where:** `src/serving/registry.py`, tested in `tests/test_registry.py`

## Python 3.13 instead of 3.12

The lessons use `python:3.12-slim`. My lockfiles, CI and image all use 3.13, so the versions I test
are the versions that run. Going back would mean regenerating and retesting everything for no gain.

## Everything in English, in one change

- **What:** code, settings, result files and API fields have English names. The model and all figures
  are the same: same data, same settings, identical probabilities before and after.
- **Why:** libraries, features and dataset columns are already in English. Two languages in one line
  of code read badly.
- **Price:** one large change, and the API changed: `/advies` is now `/advice`, `/kansen` is now
  `/probabilities`. Nothing was live yet, so nobody was using the old names.
- **Exception:** the reports in `rapport/` stay Dutch.
- **Old names:** the report of part 2 mentions files that now have another name. The tag `part-2`
  points to the last commit before I submitted it, where they all still exist.
- **What I would do differently now:** *to fill in*
