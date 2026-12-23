# The euro proxy and its assumptions

The business metric is the **euro proxy per fully booked night**. This document says what it
measures, when it is right, and what it may not claim. The calculations are tests in
`tests/test_businessrekening.py`; the figures come from `python -m src.research.experiments`
(`results/audit/`).

## The formula

Per hotel night, with k the advice, C the real number of cancellations and adr the price per night:

```
euro = adr × ( r × min(k, C)  −  w × max(k − C, 0) )
```

| Symbol | Value | Meaning | Source |
|---|---|---|---|
| r | 0.5 | margin on an extra room sold, as a share of adr | assumption from part 1, no hotel data |
| w | 2.0 | cost of a guest who has to move to another hotel: that hotel, transport, compensation, reputation | assumption from part 1, no hotel data |
| threshold | w / (r + w) = 0.80 | the k-th room pays off as long as P(at least k cancellations) ≥ 0.80 | follows from r and w (`test_threshold_follows_from_r_and_w`) |

## When the formula is right

`profit()` only knows k and C, not how many rooms the hotel has or how many are already sold. It is
exactly right if two things are true:

1. **The night is exactly full on the decision date.** Then every cancellation frees a room, and
   every extra room sold beyond the cancellations is one guest too many.
2. **Every extra room is really sold.** There is enough demand.

`profit_physical()` in `src/nights.py` calculates with the rooms themselves (booked, capacity, C, k).
With booked = capacity it gives exactly the same as `profit()`
(`test_proxy_is_exact_if_the_night_is_exactly_full`). In other cases the proxy is off:

| Situation | Example | `profit()` | `profit_physical()` | Test |
|---|---|---|---|---|
| exactly full | 100 booked, 100 rooms, C = 10, k = 5 | +250 € | +250 € | `test_proxy_is_exact_…` |
| already overbooked | 110 booked, 100 rooms, C = 10, k = 5 | +250 € | −1,000 € | `test_proxy_misses_an_overbooking_that_was_already_there` |
| rooms free | 90 booked, 100 rooms, C = 10, k = 15 | −500 € | +750 € | `test_proxy_underestimates_with_empty_rooms` |

(adr = 100 €, r = 0.5, w = 2.) The export does not say how many rooms were sold on the decision date.
That is why the evaluation stays with the proxy, and calls it that.

## What "fully booked" means here

`assess()` calls a night fully booked if the **realised** occupancy (all bookings that checked out,
including Non Refund and late bookings) is at least 95 % of the capacity. So there are three different
ideas:

| Idea | Can this export measure it? |
|---|---|
| a night that turned out busy (realised occupancy ≥ 95 %) | yes, the evaluation uses this |
| fully booked on the decision date | no: the state of the sales on T is not in it |
| a night with proven extra demand | no: refused requests are not in it |

The business metric is therefore: **the euro proxy on nights that turned out busy.** That is a
selection in hindsight. It says which nights mattered, not which nights the revenue manager saw as
full on the decision date. The capacity itself is also estimated (99th percentile of the occupied
rooms in the training: City 226, Resort 184).

## Nominal certainty against the measured share of nights with too many rooms sold

0.80 is a **nominal** level of certainty: if the distribution of the number of cancellations is right,
fewer than k rooms come free on at most 20 % of the nights. Measured (`too_many`), without a maximum:

| | validation | test |
|---|---|---|
| boosting, with spread factor | 11 % | 16 % |
| boosting, without spread factor (factor 1) | 16 % | 33 % |
| rule of thumb, with spread factor | 23 % | 31 % |

With the spread factor, boosting keeps the promise. Without the factor it does not: groups cancel
together, so the spread is wider than that of separate cancellations. With the old maximum of 5 %,
this share was 5 %, but that was because the maximum cut off k, not because of the certainty.

## Sensitivity

Two different questions, two tables.

**Robustness: the policy is fixed (certainty 0.80), the amounts change** (`robustness.csv`). For all
nine combinations of r ∈ {0.3; 0.5; 0.7} and w ∈ {1; 2; 3}, the policy stays better than doing nothing
(k = 0), on the validation and on the test. On the test it lies between 307 € (r 0.3, w 3) and
1,122 € (r 0.7, w 1) per full night.

**Best policy per scenario: for each r and w the policy may be chosen again**
(`scenario_optimum.csv`). The theory gives w / (r + w). Without a maximum, the best point on the
validation follows the theory: r 0.5 and w 1 gives 0.67 in theory and 0.65 on the validation, r 0.7
and w 1 gives 0.59 and 0.60. With the old maximum, the best point stayed at 0.825 whatever amounts you
took: the maximum made the curve insensitive to the costs. The threshold is derived from the amounts,
with a bootstrap as a check (see justification.md).

## The maximum per night: removed

In part 1 the hotel could never overbook more than 5 % of its capacity. In City, that maximum was
reached on 98 % of the test nights and made the models look equal in euros (`without_brake.csv`). It
was removed (`advice.max_share: null`). What a maximum would cost and bring (`maximum.csv`,
boosting):

| max_share | € per full night, validation | test | guests moved per full night, test |
|---|---|---|---|
| 5 % (part 1) | 357 | 633 | 0.09 |
| 7.5 % | 476 | 705 | 0.36 |
| 10 % | 479 | 721 | 0.50 |
| **none (current)** | **480** | **715** | 0.54 |

Between 10 % and no maximum there is hardly any difference: there, a maximum is almost never reached.
If the hotel wants to protect the guest more, it can set a maximum again with `max_share`; this table
shows the balance between euros and guests moved.

## What may not be claimed

- that the advice **earns** x € per night: it is a proxy under the assumptions above
- that 0.80 is a **guaranteed** safety: it is nominal, the table above shows what was measured
- that a night was full **on the decision date**

## Rollout

As long as r, w and the demand for extra rooms are not backed by hotel data, the advice belongs in
**shadow mode**: logged next to what the revenue manager decides, without automatic overbooking, and
compared afterwards. That is part 3.
