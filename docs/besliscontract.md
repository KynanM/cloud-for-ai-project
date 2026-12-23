# The decision contract

What does the hotel know at which moment, and which event does the label describe? This document
fixes that for the label, the features, the evaluation and `src.predict` together. The figures come
from `python -m src.research.audit` (`results/audit/contract.csv` and `contract_night.csv`).

## The decision

| | |
|---|---|
| Who | the revenue manager of the hotel. The model advises, the revenue manager decides |
| What | how many extra rooms the hotel may sell for a night: k |
| When | 30 days before the arrival (`label.horizon_days`, contract A below) |
| Based on | the bookings that are active at that moment, as the booking system exports them |
| Goal | an offline **proxy** for the value of the advice, not realised profit (see [business_assumptions.md](business_assumptions.md)) |

## Two possible contracts

| Contract | Decision date T | Portfolio of a night | Label |
|---|---|---|---|
| **A, per booking** (chosen) | arrival − 30 days, for every night of the stay | bookings that are active on T(arrival) | cancelled or no-show after T(arrival) |
| B, per night | that night − 30 days | bookings that are active on T(night) | cancelled or no-show after T(night) |

For the first night of a stay, A and B are the same. They differ only for later nights of a stay, in
two ways:

- **only in A:** a booking that was cancelled between T(arrival) and T(night). On T(night) the hotel
  already knows that; A still counts the room as "will come free".
- **only in B:** a booking that was made after T(arrival) but before T(night): short lead time, long
  stay. A never sees it.

## The difference, measured

| Selection | booking nights | cancellations | share of A |
|---|---|---|---|
| A per booking | 204,742 | 25,832 | 100 % |
| B per night | 207,420 | 25,422 | 101.3 % |
| in both | 203,110 | 24,200 | 99.2 % |
| only A | 1,632 | 1,632 | 0.8 % |
| only B | 4,310 | 1,222 | 2.1 % |

Per hotel night, the real number of cancellations differs between A and B by **1.55** on average on
the validation and **1.02** on the test (8 at most). The MAE of the model is 4.72 and 5.11. Those
numbers measure different things (the difference between two labels against the error of the model on
one label) and cannot be added up: they do not show which part of the model error comes from the
contract. **Measured** (`results/audit/contract_mae.csv`): the same predictions of boosting have a
MAE on the validation of 4.72 against the label of contract A and 5.18 against that of B (+0.46).
Changing the label therefore costs 0.46 per night, not the 1.55 that the difference between the
labels suggests. For logreg it is +0.50, for the rule of thumb +0.57.

## The choice and why

**Contract A.** Three reasons:

1. **What the data can honestly reconstruct.** For B you have to know again for each night which
   features a booking had on T(night). `lead_time` itself (booking to arrival) is fixed, but the time
   left between T(night) and the night differs per night, and for the bookings that are only in B the
   model has no training examples (they were booked less than 30 days ahead). One final export cannot
   give that without assumptions.
2. **The difference is small and measured.** 0.8 % and 2.1 % of the booking nights. The average
   difference per night (1.0 to 1.6) is given next to the MAE in the limitations of the report.
3. **One contract everywhere.** The label (`make_label()` in `src/data.py`), the sum per night
   (`per_night()` in `src/nights.py`), the evaluation and `src.predict` all use A.

**What A is not:** an exact reconstruction of daily advice per hotel night. For the later nights of a
long stay, the model decides with information from slightly earlier than necessary. The limitations
in the README and the report say so.

## The edges of a period

The first nights of a period share their portfolio with guests who arrived before the period. Those
guests are not in the period, so the advice for such a night would rest on an incomplete portfolio
while the occupancy is complete. On 1 January, only 24 % of the booking nights in City are in the
validation, and 8 % in Resort.

**Rule:** a hotel night only counts if at least 95 % of its booking nights come from the period
(`evaluation.min_coverage`, `coverage()` and `only_complete()` in `src/nights.py`). This drops 5
nights of City and 11 of Resort on the validation, and 4 and 7 on the test
(`results/audit/coverage.csv`). The rule holds in `src.train` (gate and spread factor),
`src.evaluate` and `src.research.experiments`. `tests/test_nights.py` and `tests/test_time_contract.py`
check it on bookings made for the test.

The end of a period does not have this problem: a guest who arrives after the end does not sleep in a
night before the end.
