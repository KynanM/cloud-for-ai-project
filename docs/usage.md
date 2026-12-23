# Usage: ask for advice, read the output, fix errors

For people who want to *use* the project. How to install and train is in the
[README](../README.md#run-it-locally). The examples use `python`; take the Python from your venv
(`.venv/bin/python` or `.\.venv\Scripts\python.exe`).

## I have a CSV and want advice

```bash
python -m src.predict data/new_bookings.csv --night 2017-08-15 --as-of 2017-07-16 --output advice.csv
```

| Option | What | Default |
|---|---|---|
| `--night` | the night you want advice for (YYYY-MM-DD) | the first arrival in the file |
| `--as-of` | the decision date: exactly 30 days before the night | taken as night − 30 days, with a warning |
| `--output` | CSV with the advice per hotel | nothing is written |
| `--metrics-json` | JSON with the time per phase and the peak memory | nothing is written |
| `--config` | another config | `configs/default.yaml` |
| `--without-schema` | do not validate the input | **for diagnosis only** |

The CSV file holds the bookings that are still active on the decision date, with the columns of the
export (see [inputcontract.md](inputcontract.md)). A valid example: `data/new_bookings.csv`.

## What do the words mean?

| Word | Meaning |
|---|---|
| **night** | the night for which the hotel decides how many extra rooms it sells |
| **as_of** (decision date) | when the hotel decides: 30 days before the arrival (contract A, [besliscontract.md](besliscontract.md)). For one advice night that is night − 30 days |
| **probability** | per booking: the probability that it is still cancelled or becomes a no-show |
| **expected** | per hotel night: the sum of those probabilities, the expected number of rooms that come free |
| **k** | how many extra rooms the hotel may sell. Chosen so that at least k rooms come free with 80 % certainty |
| **maximum** | the upper limit for k (the estimated capacity) |

## Which bookings do not count?

A booking can be valid (the schema accepts it) and still fall outside the **scope** of the model.
Those bookings do not count. They are listed with their reason in `<output>.excluded.csv`, for
example `advice.csv.excluded.csv`.

| Reason | Meaning |
|---|---|
| `non_refund` | non-refundable: in the data these do not behave like real bookings |
| `adr_too_low`, `adr_too_high` | price per night of 0 or less, or of 1,000 or more |
| `zero_nights` | a stay of zero nights |
| `lead_time_below_horizon` | booked less than 30 days before arrival: not yet known on the decision date |
| `already_arrived` | the guest has already arrived on the decision date |

The full rules: [inputcontract.md](inputcontract.md) and `src/scope.py`.

## Which files are written?

| Command | Writes |
|---|---|
| `src.predict ... --output advice.csv` | `advice.csv`, `advice.csv.excluded.csv`, and a line in `logs/predict.log` |
| `src.predict ... --metrics-json m.json` | `m.json` |
| the API | JSON in `logs/api.log` and on the console: one line per request (`"kind": "request"`) and one line per booking with input, probability, latency and model version (`"kind": "prediction"`) |

`src.predict` changes nothing in the model or in `results/`.

## The same task through the API

Start the service (it runs until `Ctrl+C`):

```bash
python -m uvicorn src.serving.api:app --port 8000
```

| Endpoint | What |
|---|---|
| `POST /advice` | `{"night", "as_of", "bookings": [...]}` → advice k per hotel, excluded bookings with their reason, latency |
| `POST /probabilities` | `{"bookings": [...]}` → the probability per booking, without advice |
| `GET /health` | whether the service runs, and which model (`run_id`, `commit`) |
| `GET /docs` | interactive documentation: try requests in the browser |

One request holds all bookings of one night, for both hotels:

```bash
curl -X POST http://127.0.0.1:8000/advice -H "content-type: application/json" \
  -d '{"night": "2017-08-15", "as_of": "2017-07-16", "bookings": [{"hotel": "City Hotel", "lead_time": 45, "arrival_date_year": 2017, "arrival_date_month": "August", "arrival_date_day_of_month": 15, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2, "children": 0, "babies": 0, "meal": "BB", "country": "PRT", "market_segment": "Online TA", "distribution_channel": "TA/TO", "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0, "reserved_room_type": "A", "deposit_type": "No Deposit", "customer_type": "Transient", "agent": 9, "adr": 120.0}]}'
```

The API needs no MLflow server and no internet: only the three model files.

## Error messages and what to do

| Message | Meaning | What to do |
|---|---|---|
| `No manifest in ... Train again with python -m src.train.` | there is no complete set of model files in the expected place yet | train first |
| `Model, advice and config do not belong together: ...` | the files do not come from the same training, or the config has changed since | train again with the config you want. Do not switch the check off |
| `Not saved. Failed gate(s): ...` (while training) | the model fails a quality or speed condition | read which gate; `--without-gates` is only for benchmarks |
| `... does not match the schema:` with a line per check | the input has a wrong type, range or value | correct the columns it names |
| `Contract A: the decision date is 30 days before the advice night ...` (reason `as_of_not_contract_a`) | `--as-of` does not match `--night` | use night − 30 days, or leave out `--as-of` |
| `No booking is within the scope of the model.` (`everything_out_of_scope`) | every booking was excluded | look at the reasons above |
| `No booking stays in the night of ...` (`no_portfolio`) | nobody stays that night | choose the right night or the right file |
| `No bookings in the request.` (`empty`) | an empty list | send at least one booking |
| `WARNING ... The model was not trained on agent = ...` | a category the model never saw | a warning, not an error: the advice is given |

Through the API, every error in the input gets a **422**, never a stack trace:

- `{"error": "invalid input", "fields": [...]}`: a field is missing or has the wrong type;
- `{"error": "input does not match the schema", "fields": [...]}`: the schema rejects it;
- `{"error": "out of scope", "reason": "...", "message": "..."}`: outside the decision contract.

Every case is tested in `results/software/error_behaviour.csv`.

## Environment variables

For normal local use you need none. A `.env` file is **not** read: set a variable in your terminal
or in Docker.

| Variable | What for | Default |
|---|---|---|
| `OVERBOOKING_CONFIG` | another config for the API (the command line uses `--config`) | `configs/default.yaml` |
| `OVERBOOKING_LOG_FORMAT` | `json` or `text` | `text`; the image sets `json` |
| `MLFLOW_TRACKING_URI` | where experiments and model versions are kept | `mlflow.db` (SQLite) in the project folder |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | number of compute threads | the image sets `1` |
| `RENDER_GIT_COMMIT` | the commit that `/health` shows | Render sets it |

## Monitoring

The figures for the report, measured on the live service:

```bash
render logs -r <service id> --tail -o text > live.log           # Render CLI, in a second window (cmd)
python -m benchmarks.live https://<service>.onrender.com        # 30 normal nights and 1 shifted one
python -m src.serving.monitoring report --log live.log
python -m benchmarks.live_load https://<service>.onrender.com   # time per phase, and 1 to 8 callers
```

`report` gives the number of requests and predictions, the median and p95 of the latency, the
distribution of the probabilities and of k, and the columns with drift.

Two commands to run after the daily batch:

```bash
python -m src.serving.monitoring check
```

reads the API logs of the last 24 hours (`--hours` for another window) and writes alarms to
`output/alerts.jsonl`: p95 above the limit, 5xx errors, many unknown categories, input drift per
column, or no requests at all.

```bash
python -m src.serving.monitoring labels --nights results/business/replay.csv
```

calculates afterwards, once the real cancellations are known, how often too many rooms were sold, per
hotel and per four weeks. The CSV has the columns `hotel`, `night`, `k`, `expected` and `actual` per
hotel night. Note: this overwrites `results/monitoring/risk_after_the_night.csv` (committed). With
the replay as input, the outcome is exactly the same.
