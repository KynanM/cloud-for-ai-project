# Shadow evaluation: how the real value would be measured

The euro proxy and the scenarios ([business_roi.md](business_roi.md)) remain estimates: the dataset
does not say how full a night was on the decision date, whether an extra room was really sold, and how
long the revenue manager now takes for a decision. Only practice can show that, without risk for the
guest: in **shadow mode** (lesson 06 p. 24). The model advises, the advice is logged, the human decides
as always.

## Setup: eight weeks, both hotels

| What | How |
|---|---|
| Every morning | the export of the active bookings goes to `POST /advice` (or the daily batch, `compose.yaml`, profile `job`), with `as_of` = today and `night` = today + 30 |
| Logged per hotel night | the advice k, the expected number, the excluded bookings, `run_id` and latency (JSON log of the API) |
| The revenue manager notes | in a fixed form (CSV, one row per hotel night): their own number of extra rooms sold, the state of the bookings on the decision date (rooms booked), and how many minutes the decision took |
| After the night | from the booking system: the real number of cancellations and no-shows, how many extra rooms were really sold, and how many guests had to move to another hotel |

The form (`shadow/form.csv`):

```
decision_date,night,hotel,booked_on_T,k_human,minutes,remark
2027-03-01,2027-03-31,City Hotel,224,6,12,
```

## What it measures

| Question | Metric | Why it is missing now |
|---|---|---|
| How often is a night really full on T? | share of nights with booked_on_T ≥ capacity | the dataset does not know the state of the bookings on T; the scenarios show that the value depends on it |
| Does the model do better than the human? | € per full night with `profit_physical()` for k_model and k_human, on the same nights | now compared with an imitated rule of thumb, not with the real decision |
| Is an extra room sold? | extra sold / k | the sale probability is now an assumption (0.5 to 1) |
| Time saved | minutes per decision, before and after | not measured |
| Risk per hotel and per month | too many per hotel per four weeks (`python -m src.serving.monitoring labels`) | measured on the history, not in production |

## Stop rule

The shadow period stops early, and the model goes back to the drawing board, if:

- the share of nights with too many rooms in one hotel goes over 20 % in four weeks (the risk limit,
  `advice.risk_limit`), or
- the API gives no advice on more than one morning (latency or errors, see the monitoring).

## Analysis plan

1. Paired comparison per hotel night: € model − € human, with a block bootstrap of 7 days (the same
   method as in `src/research/robustness.py`), only for nights that were full on T.
2. Fill in the sale probability and the share of full nights in `src/research/business.py`: from
   scenario to measurement.
3. Calculate the ROI again with the measured time saved instead of assumed maintenance hours.
4. Only if the interval of step 1 is above 0 and the stop rule never fired: take the advice out of
   shadow mode (AI assistance, lesson 06 p. 24). Full automation remains excluded.

## What already runs

`python -m benchmarks.replay` replays the test period as if a request came every morning: 153 nights,
0 errors, p95 127 ms (`results/business/replay.csv`). The monitoring runs on that replay
(`results/monitoring/`). Only the data that a hotel has to provide is missing: the state of the
bookings on T, what the human decided, and the time.
