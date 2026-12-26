# Overbooking per hotel night, based on cancellation probabilities

[![ci](https://github.com/KynanM/cloud-for-ai-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KynanM/cloud-for-ai-project/actions/workflows/ci.yml)

Cloud for AI, 2026-2027. Kynan Melsens

**Live:** <https://cloud-for-ai-project.onrender.com/docs>

A hotel knows that some guests will cancel. This service estimates how many rooms that frees on a
given night, 30 days ahead, and advises a number **k** per hotel: how many extra rooms it may sell.
The service advises, the revenue manager decides.

## Try it

The service runs on a free Render instance that sleeps after 15 minutes without traffic. The first
request can then take a minute or more; open [/health](https://cloud-for-ai-project.onrender.com/health)
to wake it up. That page also shows which commit and which model are running.

One request holds all active bookings of one night. This is the smallest valid one:

```bash
curl -X POST https://cloud-for-ai-project.onrender.com/advice \
  -H "content-type: application/json" \
  -d '{
    "night": "2017-08-15",
    "as_of": "2017-07-16",
    "bookings": [{
      "hotel": "City Hotel", "lead_time": 45,
      "arrival_date_year": 2017, "arrival_date_month": "August", "arrival_date_day_of_month": 15,
      "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
      "adults": 2, "children": 0, "babies": 0, "meal": "BB", "country": "PRT",
      "market_segment": "Online TA", "distribution_channel": "TA/TO",
      "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
      "reserved_room_type": "A", "deposit_type": "No Deposit", "customer_type": "Transient",
      "agent": 9, "adr": 120.0
    }]
  }'
```

No terminal, or on Windows? Open [/docs](https://cloud-for-ai-project.onrender.com/docs), choose
*POST /advice*, then *Try it out*, and paste the JSON between the single quotes.

The answer, shortened:

```json
{
  "night": "2017-08-15",
  "as_of": "2017-07-16",
  "confidence": 0.8,
  "advice": [{"hotel": "City Hotel", "bookings": 1, "expected": 0.24, "k": 0}],
  "excluded": []
}
```

`expected` is the expected number of cancellations. `k` is 0 because one booking is too few to sell
an extra room on. With the 62 City Hotel bookings in `data/new_bookings.csv`, k is 3 (see
[below](#run-it-locally)).

Invalid input gives a **422** that says what is wrong, for example an empty list of bookings. All
endpoints, fields and error messages: [docs/usage.md](docs/usage.md).

## Results

Three models, with the same split in time and the same metric: the error on the number of
cancellations per hotel night (MAE, lower is better).

| Model | MAE validation | MAE test |
|---|---|---|
| rule of thumb (baseline) | 6.36 | 6.87 |
| logistic regression | 5.77 | 5.35 |
| **gradient boosting** | **4.72** | **5.11** |

On the validation period (Q1 2017) the model is off by **4.72** cancellations per hotel night,
the rule of thumb of the revenue manager by **6.36**. The choice is gradient boosting without the
guest's country: it has the lowest validation MAE of the models without country, and the test
confirms the order.

The advice aims for at most 20 % of the nights with fewer free rooms than k. It does not reach that
for each hotel:
City Hotel is above it on the test, at 22 % (validation 6 %), Resort Hotel is at 10 % (validation 16 %).

The AUC gate is 0.60 (`model.minimum_auc` in `configs/default.yaml`), lower than the 0.65 in the
template of lab 5. Without country, logistic regression reaches 0.63 on the validation and boosting
0.695. A gate of 0.65 would stop the second model, while the choice between the models depends on
the MAE per hotel night, not on the AUC.

All figures with their explanation: [rapport/rapport.md](rapport/rapport.md) and
[docs/model.md](docs/model.md).

## The main choices

| Choice | Why | Evidence |
|---|---|---|
| Predict per booking, decide per night | the hotel decides per night, so the error is counted in cancellations per hotel night | [docs/metrics.md](docs/metrics.md) |
| Split in time, not at random | a random split mixes future and past: the AUC of logistic regression looks like 0.756 instead of 0.627 | `results/audit/split.csv` |
| Leave out the guest's country | 63 % of the no-shows are "Portuguese", against 18 % of the guests who came. It was probably filled in at check-in, so it gives away the answer | [docs/model.md](docs/model.md#findings) |
| Certainty of 0.80 | moving a guest costs 2 × the price, an extra room earns 0.5 × the price: 2 / 2.5 = 0.80 | [docs/business_assumptions.md](docs/business_assumptions.md) |
| One request holds all bookings of a night | k depends on all of them together. One call takes 187 ms, one call per booking 31.6 s | `results/software/mode.csv` |
| Render, built from GitHub | it is free, and it only deploys after a green CI | [docs/defense.md](docs/defense.md#render-built-from-github) |
| Train during the Docker build | the model is not in git, and a model that fails a gate never goes live | [docs/defense.md](docs/defense.md#the-model-is-trained-during-the-docker-build) |
| Drift threshold per column | one normal night always differs from a whole year, so the 0.25 of lesson 10 would raise an alarm every day | [docs/defense.md](docs/defense.md#monitoring-is-measured-from-the-log-of-the-service) |

Alternatives and prices of the choices for part 3: [docs/defense.md](docs/defense.md).

## Run it locally

You need Git and Python 3.12 or newer. The CI uses 3.13; Python 3.11 does not work, because numpy
2.5 needs at least 3.12. No Docker, account or API key: the training data is already in `data/`.

Run everything from the root of the project. You do not have to activate the venv.

**Windows (PowerShell)**

```powershell
git clone https://github.com/KynanM/cloud-for-ai-project.git
cd cloud-for-ai-project
py -3.13 -m venv .venv                # or py -3.12
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.predict data/new_bookings.csv --night 2017-08-15 --as-of 2017-07-16 --output advice.csv
```

**macOS and Linux**

```bash
git clone https://github.com/KynanM/cloud-for-ai-project.git
cd cloud-for-ai-project
python3.13 -m venv .venv                # or python3.12
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.train
.venv/bin/python -m src.predict data/new_bookings.csv --night 2017-08-15 --as-of 2017-07-16 --output advice.csv
```

1. **Install:** the packages to train, evaluate and predict, with fixed versions.
2. **Train** (about 10 s): saves the model in `models/`, only if it passes every quality and speed
   gate.
3. **Predict:** the advice for the night of 15 August 2017, decided 30 days earlier. It ends with:

```text
Advice for the night of 15-08-2017 (confidence 80%):
  City Hotel     62 bookings, 8.4 cancellations expected: overbook 3 room(s)
  Resort Hotel   14 bookings, 1.1 cancellations expected: overbook 0 room(s)
```

The line `WARNING ... agent = 229.0` is not an error: one booking comes from an agent the model
never saw.

**Start the API** (on Windows with `.\.venv\Scripts\python.exe`), then open
<http://127.0.0.1:8000/docs>:

```bash
.venv/bin/python -m uvicorn src.serving.api:app --port 8000
```

**Run the tests** after training; without a model, the tests that need one are skipped:

```bash
.venv/bin/python -m pytest -m "not part3"
```

The tests of part 3 (API, MLflow, monitoring) also need the development packages:
`pip install --require-hashes -r requirements-dev.lock`. After that, `pytest` runs everything and
`pytest -m "not slow"` is the quick check.

## Deployment (part 3)

Every merge to `main` starts GitHub Actions: tests, training, and a build of the Docker image. Only
if all of that is green, Render builds the image from this repository and puts it live. The model is
trained during that build, so it is not in git.

The service logs every prediction with its input, probability, latency and model version. From that
log come the latency figures and the drift check.

One advice takes **183 ms** (p95) in the container on 1 vCPU, measured on my own computer
(`results/serving/container.csv`). On the free Render instance, with 0.1 vCPU, it takes **575 ms**
(p95) inside the service and **1,282 ms** for the caller, measured on the public URL on 23 December
2026 with 31 requests (`python -m benchmarks.live` and the log of the service). For the caller that
is over my limit of 1,000 ms, which I set for 1 vCPU. What that means:
[docs/defense.md](docs/defense.md#the-live-service-breaks-on-latency-first).

**Batch.** `.github/workflows/nightly.yml` is scheduled every night. It calculates the advice for one
example night and keeps it as `advice.csv` with the run. The live URL does the same calculation on request.

Setup and rollback: [docs/deployment.md](docs/deployment.md). Why Render:
[docs/adr/0001-waar-het-draait.md](docs/adr/0001-waar-het-draait.md).

## Where to find what

| File or folder | What |
|---|---|
| `notebooks/01_exploratie.ipynb` | exploring the data: what is in it, what is broken, what becomes the label |
| `src/data.py` | read the export, clean it, and determine the label at the decision date |
| `src/schema.py` | the input rules with Pandera: columns, types and limits |
| `src/train.py` | the split in time, the models, the gates, and saving the model |
| `src/evaluate.py` | the three models side by side on validation and test |
| `src/predict.py` | `run_job()`: from bookings to the advice k. The API and the command line both use it |
| `src/nights.py` | from probabilities per booking to k per hotel night |
| `src/serving/` | the API, the monitoring and the MLflow registry |
| `src/research/`, `benchmarks/` | my own extension: experiments and speed measurements. The API does not need them |
| `configs/default.yaml` | all settings: features, split, model, advice |
| `tests/` | the tests that GitHub Actions runs |
| `.github/workflows/` | `ci.yml` tests and builds every change; `nightly.yml` is scheduled to calculate the advice every night |

New here? Read this page, then [docs/defense.md](docs/defense.md). That is enough to understand the
project. [docs/README.md](docs/README.md) says what every other document is for.

| I want to ... | Document |
|---|---|
| read the reports (Dutch) | [part 2](rapport/rapport.md), [part 3](rapport/rapport_deel3.md) |
| know why it is built this way | [docs/defense.md](docs/defense.md) |
| see how the parts work together | [docs/architectuur.md](docs/architectuur.md) |
| understand the model, with all results | [docs/model.md](docs/model.md) |
| see every choice with its options and figures | [docs/justification.md](docs/justification.md) |
| test, train or repeat the research | [docs/ontwikkelen.md](docs/ontwikkelen.md) |

`docs/justification.md` and the text in the notebook are still in Dutch.

### Reading the report of part 2?

After part 2, the files got English names. The report mentions the old ones, such as
`resultaten/evaluatie.csv`. [Commit `b4482f3`](https://github.com/KynanM/cloud-for-ai-project/tree/b4482f3668231b00289f3d70fb3971d69712231a)
shows the repository as it was then, with every file under the name in the report.

## Main limitations

- **It is a study on historical data:** two Portuguese hotels, 2015 to 2017. The advice does not
  guarantee that no guest ever has to be moved to another hotel.
- **The euros are a proxy.** They hold if the night is exactly full at the decision date and every
  extra room is sold ([docs/business_assumptions.md](docs/business_assumptions.md)).
- **Country is not used,** because it was probably filled in after the decision date. Segment and
  agent still partly point to it.
- **The risk per hotel and per month** sometimes exceeds the limit of 20 %. The monitoring checks
  that once the real cancellations are known ([docs/usage.md](docs/usage.md#monitoring)).

The full list: [docs/model.md](docs/model.md#limitations).

## Data and license

- **Dataset:** *Hotel booking demand* (Antonio, Almeida & Nunes, 2019, *Data in Brief* 22,
  <https://doi.org/10.1016/j.dib.2018.11.126>), via
  [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). License on Kaggle:
  Attribution 4.0 International (CC BY 4.0). It is in `data/hotel_bookings.csv`.
- **Code:** written for the course Cloud for AI (VIVES, 2026-2027). It has no separate license.
- **Contact:** Kynan Melsens, kynan.melsens@student.vives.be
