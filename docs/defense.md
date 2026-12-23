# Defense: what I built and why

How the project works, how to read the code, and every choice with its reason. One block per choice:
what, why, the alternative, the price, what I would do differently now, and where it is in the code.
Update this file in the same pull request as the change.

1. [The project in one minute](#the-project-in-one-minute)
2. [How the repository is organised](#how-the-repository-is-organised)
3. [How to read the code](#how-to-read-the-code)
4. [Choices about the advice and the model](#choices-about-the-advice-and-the-model) (parts 1 and 2)
5. [Choices about the live service](#choices-about-the-live-service) (part 3)
6. [What is still weak](#what-is-still-weak)

## The project in one minute

- **The problem:** some guests cancel, and their room stays empty. A hotel can sell a few rooms
  extra, but a guest who arrives at a full hotel has to be walked to another one.
- **The decision:** 30 days before a night, how many extra rooms may each hotel sell? That number
  is **k**. The model advises, the revenue manager decides.
- **How:** the model gives every active booking a probability of cancelling. Added up per hotel
  night that is the expected number of cancellations. k is the largest number of rooms that becomes
  free with at least 80% certainty.
- **Is it better than today?** On the validation period the model is off by 4.72 cancellations per
  hotel night, the rule of thumb by 6.36 (`results/evaluation.csv`).
- **Three metrics:** the error per hotel night (model), the p95 latency of one advice with a limit
  of 1,000 ms (software), and euro per fully booked night (business).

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

**Is this not too much code?** The core is small: `run_job()` and the modules it calls. The research
and the benchmarks are there because every choice below needed a measurement, and anyone can run
those again. If I started now, I would keep them smaller and stop as soon as a choice was clear.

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

## How to read the code

Read these seven functions in this order. Together they are the whole project; the rest supports
them.

| # | Function | What to see there |
|---|---|---|
| 1 | `run_job()` in `src/predict.py` | the five steps of an advice, in order, each with its own timer |
| 2 | `make_label()` in `src/data.py` | which bookings are still active 30 days before arrival, and what counts as a cancellation |
| 3 | `per_night()` in `src/nights.py` | a booking counts in every night of its stay; the probabilities are added up |
| 4 | `advice()` in `src/nights.py` | the formula for k |
| 5 | `limits()` and `splits()` in `src/train.py` | training, validation, retraining and test, in time |
| 6 | `build_and_save()` in `src/train.py` | measure, check the gates, retrain, check the speed, save |
| 7 | `advice()` in `src/serving/api.py` | request in, `run_job()`, log, answer out |

### One advice, by hand

The night of 1 April 2017 for City Hotel, with the formula from `advice()` in `src/nights.py`:

1. 214 bookings are active. Their probabilities add up to 37.13: the expected cancellations.
2. The variance is the sum of p × (1 − p) = 28.55. If all bookings cancelled independently, the
   spread would be √28.55 = 5.34.
3. Groups cancel together, so the real spread is wider. For City Hotel the factor is 2.45, measured
   on the validation period: 5.34 × 2.45 = 13.09.
4. For 80% certainty: 37.13 + 0.5 − 0.842 × 13.09 = 26.6. Rounded down, **k = 26**.

The 0.5 corrects for using a smooth normal curve to count whole rooms. The 0.842 is the point that
80% of a normal curve lies above, counted in spreads below the mean.

On this night 24 of those bookings really cancelled, so k = 26 was two rooms too many. That is what
80% certainty means: it is wrong on some nights, and the aim is at most one in five.

### Words that come back

| Word | Meaning here |
|---|---|
| portfolio | all active bookings that include one night |
| as_of | the decision date: 30 days before the night |
| gate | a check that must pass before a model is saved |
| manifest | a small file that ties model, settings, config and data of one training run together |
| scope | the bookings the model was trained for and may judge |
| embargo | the gap in time between training and evaluation |
| PSI | one number for how far a distribution has moved from the training data |

## Choices about the advice and the model

### The error is measured per hotel night

- **What:** the model metric is the mean absolute error (MAE) of the number of cancellations per
  hotel night. Accuracy is not reported as the metric.
- **Why:** the decision is made per night and uses the sum of the probabilities. An error of 4.72
  means almost five rooms, which a revenue manager understands.
- **Alternative:** accuracy per booking. Only 14.3% of the active bookings still cancel, so a model
  that never predicts a cancellation is already 85.7% accurate and useless.
- **Price:** errors of single bookings can cancel each other out within a night. The AUC, measured
  next to it, still shows whether the model ranks bookings well.
- **What I would do differently now:** report the error per month from the start. The average hides
  that City Hotel is 8.3 cancellations too low per night in January and 6.4 too high in June.
- **Where:** `summary()` in `src/nights.py`, `results/evaluation.csv`

### The certainty of 0.80 comes from the cost of a mistake

- **What:** k is the largest number for which the chance of at least k cancellations is 0.80 or more.
- **Why:** an extra room that becomes free earns 0.5 × the price. A guest who has to be walked costs
  2 × the price. The k-th room pays off from a certainty of 2 / (0.5 + 2) = 0.80.
- **Alternative:** the best point on the validation curve, 0.725. It earns €13.9 more per full night,
  but the 90% interval runs from −€34.9 to +€56.6, on only 30 full nights. That is no proof.
- **Price:** 0.5 and 2 are my assumptions, not figures from a hotel. The euros are a proxy for the
  same reason.
- **What I would do differently now:** ask a revenue manager for both amounts before building. They
  decide the threshold, and the threshold decides every advice.
- **Where:** `advice.confidence` and `amounts` in `configs/default.yaml`, `advice()` and `profit()`
  in `src/nights.py`, `results/audit/threshold.csv`

### No fixed maximum per night

- **What:** part 1 had a maximum of 5% of the rooms per night. I removed it in part 2.
- **Why:** in City Hotel the advice hit that maximum on 98% of the test nights. The maximum decided,
  not the model, so all models looked equally good.
- **Alternative:** keep a maximum. It is still one setting (`max_share`).
- **Price:** more walked guests: 0.54 per full night on the test instead of 0.09.
- **Changed since part 1:** I wrote there that the revenue manager always sets a maximum. That is
  still possible, but it is no longer switched on. The manager still decides whether to follow k.
- **What I would do differently now:** let the hotel set the maximum, as a safety limit on top of
  the advice, and always measure the model with and without it.
- **Where:** `advice.max_share` in `configs/default.yaml`, `with_advice()` in `src/nights.py`

### The data is split in time, with a gap

- **What:** training until 30 November 2016, validation January to March 2017, test April to August
  2017. After the choice the model is trained again until 28 February 2017.
- **Why:** the hotel also predicts the future from the past. The gap makes sure that the outcome of
  every training booking was known on the first decision date after it.
- **Alternative:** a random split. That gives logistic regression an AUC of 0.756 instead of 0.627:
  too optimistic, because bookings from the same period are on both sides.
- **Price:** only one winter to choose on, 164 hotel nights.
- **What I would do differently now:** compare the models over several quarters from the start. I
  added that later (`src/folds.py`), and it weakened my conclusion: see the next block.
- **Where:** `limits()` and `splits()` in `src/train.py`, `tests/test_split.py`

### Gradient boosting, without the country of the guest

- **What:** three models with the same split and metric. Boosting has the lowest error: 4.72 against
  5.77 (logistic regression) and 6.36 (rule of thumb).
- **Why without country:** the country is probably filled in at check-in. Of the no-shows, who never
  arrived, 63% are Portuguese, against 18% of the guests who checked out. The column then holds the
  outcome itself: that is leakage.
- **Alternative:** keep the country. The error drops to 4.58, but on information the hotel probably
  does not have 30 days ahead.
- **Price:** a slightly higher error. And over four quarters boosting is not demonstrably better
  than logistic regression (7.10 against 7.25), only on the most recent one.
- **What I would do differently now:** ask the owner of the data when each field is filled in,
  before the first model. I had to derive it from the figures.
- **Where:** `features` in `configs/default.yaml`, `boosting()` in `src/train.py`,
  `results/audit/rolling_origin.csv`

### A model is only saved if it passes every gate

- **What:** `src.train` stops without saving if one check fails: AUC at least 0.60, error lower than
  the rule of thumb, predicted against real between 0.8 and 1.25 per hotel, too many rooms on at
  most 20% of the nights per hotel, p95 at most 1,000 ms, and a file of at most 50 MB.
- **Why:** a check that only warns is ignored. This one stops the Docker build, so the old version
  stays live.
- **Alternative:** look at the figures by hand before every deploy. That fails the first time
  somebody is in a hurry.
- **Price:** the gates look at the validation period only. City Hotel passes there with 6% of the
  nights, but reaches 22% on the test, above my own limit of 20%.
- **What I would do differently now:** check the risk over several quarters instead of one winter,
  so that a busy summer counts too.
- **Where:** `src/gates.py`, `check_gates()` in `src/train.py`

### Input is checked in two layers, and unsuitable bookings are left out

- **What:** Pydantic checks each field of the request. Pandera then checks the whole table, for
  example a date that does not exist. After that `src/scope.py` leaves out bookings the model was
  never trained on, such as those made less than 30 days ahead, and gives the reason.
- **Why two layers:** the command line has no Pydantic, so the table check protects both routes. The
  allowed values are written once, in `src/schema.py`.
- **Why leave out and not refuse:** one odd booking among hundreds should not block the advice. The
  answer lists what was left out, so nothing disappears silently.
- **Price:** the check takes the most time inside the service: 151 of 396 ms on Render.
- **What I would do differently now:** measure on Render first, and then decide whether the API
  needs both layers for the same fields.
- **Where:** `Booking` in `src/serving/api.py`, `INPUT_DATA` in `src/schema.py`, `check_scope()` in
  `src/scope.py`

## Choices about the live service

### Batch: one night at a time

- **What:** the inference mode is batch. The design is one calculation per night, for the night 30
  days later, with all bookings of both hotels at once. The advice is ready in the morning, so
  nobody has to wait for it.
- **Why:** lesson 6 asks whether the input exists beforehand. It does: the bookings of that night are
  in the system on the decision date, and one new night is due per day. k also depends on all
  bookings together. The lecturer asked the same after part 1: why not at night?
- **Why is there an endpoint then?** The assignment asks for a public URL. It runs the same
  calculation on request: `run_job()`, a whole night per request. Calculating again only makes sense
  on the decision day itself, because `src/scope.py` accepts no other decision date. The limit of
  1,000 ms is for this case only, where somebody does wait.
- **Does it run at night now?** Yes, on GitHub Actions, every night at 03:17 UTC. The workflow trains
  the model, calculates the advice with the same `run_job()`, and keeps `advice.csv` for 90 days. That
  is what lesson 6 calls batch: a fixed schedule, computed beforehand, and stored. The dataset stops
  in 2017, so the input is the example export and the advice is the same every night. It shows that
  the route works, not that a hotel uses it. Render still calculates only when somebody calls it.
- **How long does it take?** 3.9 s per advice with a fresh container, measured on my own computer
  (`results/serving/comparison.csv`).
- **Why GitHub Actions and not Render?** It is free, and the test workflow already runs there. GitHub
  can start a scheduled run late, which does not matter for a decision 30 days ahead.
- **Does it run at night now?** No. No schedule is set up, and the live service only calculates when
  somebody calls it. The job itself exists and was measured: 3.9 s per advice with a fresh container
  (`results/serving/comparison.csv`).
- **Alternative:** online, one call per booking. For 358 bookings that took 31.6 s, against 187 ms in
  one call (measured locally, `results/software/mode.csv`), because every call has a fixed cost.
- **Price:** the advice does not know what happened after the calculation. In the triangle of lesson 6
  I choose throughput and cost, and give up latency.
- **What I would do differently now:** read the real export of the hotel, and store every advice in a
  database, next to the predictions of the API.
- **Where:** `run_job()` in `src/predict.py`, `.github/workflows/nightly.yml`, the job `advice-job` in
  `compose.yaml`, `advice()` in `src/serving/api.py`
- **What I would do differently now:** set up the nightly schedule and store every advice in a
  database, so that it is ready in the morning.
- **Where:** `run_job()` in `src/predict.py`, the job `advice-job` in `compose.yaml`, `advice()` in
  `src/serving/api.py`

### Render, built from GitHub

- **What:** Render builds the `Dockerfile` from this repository and runs it in Frankfurt.
- **Why:** it is free, needs no credit card, and it is the route of lessons 9 and 10. Render waits
  for the GitHub checks, so a red workflow stops a deploy.
- **Alternatives:** Hugging Face, my plan in part 1, now asks for a paid subscription for a Docker
  Space (lesson 9). An image from Docker Hub does not redeploy automatically on Render.
- **Price:** a free instance sleeps after 15 minutes, and waking up takes about a minute.
- **What I would do differently now:** deploy an empty service in the first week. The platform changed
  its terms, and 0.1 CPU changed my latency; I found out about both late. For real use I would pay
  for an instance that does not sleep: on 23 December the service once did not wake up.
- **Where:** `Dockerfile`, `.github/workflows/ci.yml`, `docs/deployment.md`

### The model is trained during the Docker build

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
- **What I would do differently now:** build the image once in GitHub Actions, test it, and let
  Render run exactly that image. Now GitHub and Render each build and train their own. With the same
  data, seed and package versions two trainings on one computer gave an identical file, but I did
  not compare the file on Render.
- **Where:** the build stage in `Dockerfile`, `health()` in `src/serving/api.py`

### A red workflow stops a deploy

- **What:** Render deploys `main` only after the jobs `test` and `image` are green.
- **Proof:** in pull request 19 I removed, on purpose, the rule that a request holds at least one
  booking. An empty list then gave a 500 instead of a 422. Two tests and the smoke test of the image
  failed, so the mistake was stopped twice.
- **Alternative:** deploy at every push. That is faster, but this mistake would have been live.
- **Price:** a change is live a few minutes later, and a failing test also blocks an urgent fix.
- **What I would do differently now:** let the smoke test also ask for one valid advice and check k.
  Now it only checks that `/health` answers and that an empty list gives a 422. The tests in the job
  `test` do check the advice, but not on the image itself.
- **Where:** `.github/workflows/ci.yml`, and Auto-Deploy "After CI Checks Pass" on Render

### The live URL can be tried without a manual

- **What:** `/` goes to `/docs`, and `/docs` fills in a request that returns an advice: three
  bookings, two of guests who cancelled before, give k = 1. Stays of more than 365 week or weekend
  nights and nights outside 2015 to 2100 give a 422.
- **Why:** the bare URL gave a 404, and the default values of `/docs` gave a 422, because a lead time
  of 0 is outside the model. A stay of 1,000 billion nights or a night in the year 1 gave a 500,
  because the date arithmetic overflowed. That is a mistake of the caller, so it needs a 422.
- **Alternative:** catch the overflow where it happens. A bound per field is simpler, and the answer
  names the field that is wrong.
- **Price:** the limits are choices. The longest stay in the training data has 50 week nights, so 365
  refuses no real booking.
- **What I would do differently now:** try extreme values before the first deploy: zero, very large,
  and dates far away. The two 500s were easy to find once I looked for them.
- **Where:** `MAX_STAY` in `src/schema.py`; `EXAMPLE_ADVICE`, `AdviceRequest` and `root()` in
  `src/serving/api.py`; tested in `tests/test_api.py`

### Every prediction is logged with its full input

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
  lines go to the console, which Render shows under Logs and keeps for 7 days.
- **Where it should live:** in a database outside the service, because the outcome of a prediction is
  only known after 30 days.
- **What I would do differently now:** set up that database from the start, with one write per request
  instead of one line per booking. In the load test 7 of the 65 requests were missing from the log,
  because Render drops lines above its limit.
- **Where:** `log_predictions()` in `src/serving/api.py`, tested in `tests/test_monitoring.py`

### Monitoring is measured from the log of the service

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
- **What I would do differently now:** fix the rule for the threshold before looking at the test
  nights. I chose the highest value of a normal night after seeing that the 95th percentile gave an
  alarm on 37 of the 153 test nights. I would also compare a summer night with last summer, not with
  the whole year.
- **Where:** `report()` and `drift_thresholds()` in `src/serving/monitoring.py`

### The live service breaks on latency first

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
- **What I would do differently now:** measure the whole path from the start, as lesson 6 says, and
  on the machine that will run it. I would also write the log after sending the answer, so nobody
  waits for it.
- **Where:** `benchmarks/live_load.py`, `results/serving/live_load.csv`

### MLflow compares the models and keeps the chosen one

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
- **What I would do differently now:** use MLflow from the first experiment. I started with CSV files
  and my own layer, and had to replace that later.
- **Where:** `src/serving/registry.py`, tested in `tests/test_registry.py`

### Python 3.13 instead of 3.12

The lessons use `python:3.12-slim`. My lockfiles, CI and image all use 3.13, so the versions I test
are the versions that run. Going back would mean regenerating and retesting everything for no gain.

### Everything in English, in one change

- **What:** code, settings, result files and API fields have English names. The model and all figures
  are the same: same data, same settings, identical probabilities before and after.
- **Why:** libraries, features and dataset columns are already in English. Two languages in one line
  of code read badly.
- **Price:** one large change, and the API changed: `/advies` is now `/advice`, `/kansen` is now
  `/probabilities`. Nothing was live yet, so nobody was using the old names.
- **Exception:** the reports in `rapport/` stay Dutch.
- **Old names:** the report of part 2 mentions files that now have another name. Commit
  [`b4482f3`](https://github.com/KynanM/cloud-for-ai-project/tree/b4482f3668231b00289f3d70fb3971d69712231a) is the last one before I
  submitted it, where they all still exist.
- **Old names:** the report of part 2 mentions files that now have another name. The tag `part-2`
  points to the last commit before I submitted it, where they all still exist.
- **What I would do differently now:** start in English. Changing it later touched almost every file.

## What is still weak

I know these points and did not hide them. Each one is explained in the block above it belongs to.

| Weak point | Figure | What would solve it |
|---|---|---|
| City Hotel gets too many rooms in summer | 22% of the test nights, limit 20%; 45% in July 2017 | more years of data. A certainty per hotel (0.85 and 0.875) halved the risk on the validation for 2% fewer euros (`results/audit/confidence_per_hotel.csv`) |
| the euros are a proxy | cost figures are assumptions | real figures from a hotel, and first running next to the manager without using the advice |
| the whole path is slower than the limit | p95 1,282 ms, limit 1,000 ms | a faster instance |
| the nightly batch uses an example export | the same 76 bookings every night | the real export of a hotel, and a database for the advice |
| the nightly batch is not scheduled | the live service calculates on request | a scheduled job and a place to store the advice |
| the log does not last | 7 days on Render, outcome after 30 | a database outside the service |
| the service once did not wake up | 23 December 2026, cause unknown | an instance that does not sleep |
| there is no login | anyone with the URL can ask | an API key, before real bookings are sent |
