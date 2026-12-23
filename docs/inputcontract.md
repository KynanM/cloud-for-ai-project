# The input contract: what the system accepts, and what it refuses

The command line (`python -m src.predict`) and the API (`POST /advice`) follow the same contract:
both use `run_job()` in `src/predict.py`. Code: `src/schema.py` (form), `src/scope.py` (scope and
decision contract), `src/serving/api.py` (fields of the request).

## Three layers

| Layer | Question | Where | On an error |
|---|---|---|---|
| 1. Form per field | does each field have the right type, range and an allowed value? | Pydantic (`Booking` in `src/serving/api.py`), then Pandera (`schema.input_schema()`) | API: 422 that says per field what is wrong. Command line: stops with a summary per check |
| 2. Scope per booking | may the model say something about this booking? | `src/scope.py` | the booking is excluded, with a reason (policy `exclude`), or the whole request fails (policy `reject`) |
| 3. Decision contract for the request | is the decision date right, and is there a portfolio for the night? | `check_scope()` | API: 422 with a reason. Command line: stops with exit code ≠ 0 |

Layer 1 checks whether an export is valid. Layer 2 checks whether the model may say something about
it: the input schema deliberately accepts bookings that occur in real exports but were left out of
the training. Without layer 2, the hotel got advice on bookings the model was never trained on.

## Layer 2: reasons per booking

The same rules as the cleaning before training (`clean()` uses the same predicates, tested on the
full export in `tests/test_scope.py`).

| Reason | Rule | Where it comes from in the training |
|---|---|---|
| `non_refund` | `deposit_type == "Non Refund"` | out of scope since part 1: 99 % is marked as cancelled, a known data error |
| `adr_too_low` | `adr ≤ 0` | not a real sale |
| `adr_too_high` | `adr ≥ 1,000` | typing error; the schema accepts up to 10,000 |
| `zero_nights` | weekend nights plus week nights = 0 | not a stay |
| `lead_time_below_horizon` | `lead_time < 30` | on its own decision date the booking did not exist yet (`make_label()`): the model never saw such bookings |
| `already_arrived` | stays in the advice night, but arrived before the decision date | no longer an active booking on the decision date |

Policy: `inference.out_of_scope` in `configs/default.yaml`. `exclude` (default) gives the advice on
the bookings within scope and reports the excluded bookings with their reason; `reject` makes the
whole request fail.

## Layer 3: the decision contract (contract A)

The decision date `as_of` is `horizon_days` (30) before the advice night: for the bookings that
arrive on a night, the hotel decides 30 days before that arrival
([besliscontract.md](besliscontract.md)).

| Rule | Reason on an error |
|---|---|
| `night − as_of = 30 days`. Without `as_of` this is assumed, with a warning in the log | `as_of_not_contract_a` |
| at least one booking | `empty` |
| at least one booking within scope | `everything_out_of_scope` |
| at least one booking within scope stays in the advice night | `no_portfolio` |

**Why there is no rule "booked after the decision date".** A booking that includes the advice night
has arrival ≤ night. So booked = arrival − lead_time ≤ night − 30 = as_of as soon as
lead_time ≥ 30. `lead_time_below_horizon` therefore already covers that check; a separate rule would
never catch anything else.

Bookings that do not include the advice night (an export also holds later arrivals) are valid but do
not count for this night. They are not reported as excluded.

## Output

| Channel | Success | Invalid or outside the contract | Unexpected error |
|---|---|---|---|
| Command line | exit code 0; advice in the log and, with `--output`, as CSV; excluded bookings in `<output>.excluded.csv` | exit code 1 with the summary or the reason | exit code 1, traceback |
| API | 200 with `advice`, `excluded`, `latency_ms` | 422 with `fields` or `reason`; never a traceback | 500 with only `run_id`; the traceback is in the log |

The advice itself is checked against `schema.ADVICE` before it leaves the system: `k ≥ 0`,
`k ≤ maximum`, one row per hotel night.

## Measured

`python -m benchmarks.bench_error_behaviour` sends 18 cases to the API and 17 to the command line
(invalid JSON exists only for the API): valid, each reason of layer 2 separately, 10 % Non Refund
among valid bookings, without `country`, an unknown agent, an empty list, 31 February, an unknown
segment or hotel, a wrong type, a wrong decision date, everything out of scope, a night without a
portfolio, and no JSON. **35 of 35 are right**: the right outcome, the right status or exit code, the
right reason, and no traceback in any API answer. A refusal by the API takes 3 to 55 ms. Result:
`results/software/error_behaviour.csv`; the same list runs in `tests/test_error_behaviour.py`.
