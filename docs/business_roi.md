# Business metric: scenarios and a net estimate

The business metric is the net revenue per fully booked night compared with not overbooking (project
proposal, part 1). The euro proxy (`profit()` in `src/nights.py`) calculates it under two
assumptions: the night is exactly full on the decision date, and every extra room advised is also sold
([business_assumptions.md](business_assumptions.md)). This document varies those assumptions and
estimates a net value per month. Every input is labelled: **measured**, **estimated** or **assumed**.

Code: `src/research/business.py`. Fixed in advance: `configs/experiments/e8_business.yaml`,
`e8b_roi.yaml`, `e8c_relation.yaml`. The MLflow experiments have the same names.

## 1. Business stress test: 108 scenarios

`profit_physical()` calculates with the real rooms: how many were booked on the decision date
(`booked/capacity`), which share of the extra rooms advised is sold (`sale_probability`), how large the
capacity really is, and what a guest who has to move to another hotel costs (`w`). With booked =
capacity and a sale probability of 1 it is exactly the proxy (`tests/test_businessrekening.py`).

Grid: booked/capacity {0.95; 1.00; 1.03} × sale probability {0.5; 0.8; 1.0} × capacity
{×0.9; ×1.0; ×1.1} × w {1.5; 2; 3; 4}. Validation, fully booked nights.

**€ per full night, boosting − rule of thumb** (capacity as estimated; the other capacities give the
same pattern):

| booked / capacity | sale probability | w = 1.5 | w = 2 | w = 3 | w = 4 |
|---|---|---|---|---|---|
| 0.95 | 0.5 | −89 | −89 | −89 | −89 |
| 0.95 | 0.8 | −141 | −141 | −141 | −141 |
| 0.95 | 1.0 | −160 | −157 | −149 | −142 |
| 1.00 | 0.5 | −81 | −79 | −75 | −71 |
| 1.00 | 0.8 | −20 | +10 | +70 | +130 |
| **1.00** | **1.0** | +86 | **+151** | +282 | +412 |
| 1.03 | 0.5 | −8 | +13 | +53 | +94 |
| 1.03 | 0.8 | +144 | +215 | +357 | +500 |
| 1.03 | 1.0 | +406 | +551 | +842 | +1,132 |

| | |
|---|---|
| Decision rule, in advance | boosting is called robust for the business if it earns at least as much as the rule of thumb in at least 90 % of the scenarios on the validation |
| Outcome | **not robust for the business**: boosting ≥ rule of thumb in **49 %** of the scenarios (test: 51 %). Compared with not overbooking (k = 0): 93 % |
| Where boosting loses | **if the night is not full on the decision date** (booked 95 %: better in 0 of the 36 scenarios), and if only half of the extra rooms is sold. Then there are still empty rooms: whoever advises more rooms (the rule of thumb overestimates the number of cancellations) sells more without having to move anyone. The more careful advice of boosting leaves money on the table there |
| Where boosting wins | if the night is full or more than full (booked 100 %: 56 % of the scenarios, 103 %: 92 %), and all the more as moving a guest costs more (w): there the rule of thumb pays for its overestimate |
| What that means | the value of the model is in the **nights that are really fully booked**, exactly the decision that overbooking is about. On a night with empty rooms, overbooking is not a question. For the rollout that gives a rule: only use the advice for nights that are fully booked on the decision date. The dataset does not say whether they are: that takes the state of the bookings on T (shadow mode, section 3) |

Evidence: `results/audit/business_scenario.csv`, `business_scenario_summary.json`,
`results/figures/business_scenario.png`.

## 2. Net value per month

```
gross per month   = Δ € per full night (boosting − rule of thumb) × full hotel nights per month
net per month     = gross − infrastructure − maintenance hours × hourly rate
payback time      = one-off development hours × hourly rate / net per month
```

| | Pessimistic | Base | Optimistic | Source |
|---|---|---|---|---|
| Δ € per full night | −141 (p10 of the scenarios) | +158 (booked = cap., sale probability 1, w = 2) | +454 (p90) | **measured** on the validation, scenario: assumed |
| full hotel nights per month (both hotels) | 21.5 | 21.5 | 21.5 | **measured**: occupancy in the training |
| gross per month | −3,025 € | 3,403 € | 9,763 € | calculated |
| infrastructure per month | 0.04 € | 0.04 € | 0.04 € | **measured** (`results/serving/costs.json`) |
| maintenance per month | 16 h → 960 € | 8 h → 480 € | 4 h → 240 € | **assumed** (`configs/roi.yaml`, 60 €/h) |
| **net per month** | **−3,985 €** | **2,923 €** | **9,523 €** | calculated |
| one-off (120 h) | 7,200 € | 7,200 € | 7,200 € | **assumed** |
| payback time | never | **2.5 months** | 0.8 months | calculated |

The net value depends mostly on one unknown: how full the night really is on the decision date
(`results/figures/roi_tornado.png`). The infrastructure hardly matters. **This is an estimate under
scenarios, not a measured ROI.** The README only makes an ROI claim with that label. Evidence:
`results/business/roi.csv`.

## 3. What it takes to measure the real value

See [shadow_protocol.md](shadow_protocol.md): eight weeks of advice next to the decision of the
revenue manager, with the state of the bookings on the decision date and the time per decision. The
chain for that already runs: `python -m benchmarks.replay` sends every night of the test period to the
API as a real request (153 nights, 0 errors, p95 127 ms, `results/business/replay.csv`).

## 4. Is the ML metric related to the business metric?

Part 1 assumed: if the error on the number of cancellations per night goes down, the profit per night
goes up. Over all 38 variants from the experiments (models, feature sets, complexity, weighting, the
four quarters of the rolling origin): **Spearman ρ = −0.72, p < 0.001**. A lower MAE goes together with
more euros per full night: the hypothesis of part 1 is confirmed. Between |bias| and the share of
nights with too many rooms there is no demonstrable relation (ρ = 0.21, p = 0.29, n = 29). Evidence:
`results/audit/metric_relation.csv`, `results/figures/mae_vs_euro.png`. See also
[metrics.md](metrics.md).
