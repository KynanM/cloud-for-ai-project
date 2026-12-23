# The three metrics and how they connect

Lesson 03: one ML metric, one software metric, one business metric, each with a reason. Lesson 06
p. 23: you optimise one, the other is a limit. This document puts them together and shows how one
leads to the other.

```mermaid
flowchart LR
  subgraph ML["ML metric (optimise)"]
    MAE["MAE per hotel night"]
    BIAS["bias, predicted/real"]
    CAL["calibration per hotel (ECE)"]
  end
  subgraph DECIDE["Decision"]
    K["advice k<br/>P(≥ k cancellations) ≥ 0.80"]
    RISK["too many per hotel<br/>(limit 20 %)"]
  end
  subgraph BUSINESS["Business metric"]
    EURO["€ per full night"]
    MOVED["guests moved"]
    ROI["net € per month"]
  end
  subgraph SOFT["Software metric (limit)"]
    LAT["p95 latency ≤ 1,000 ms"]
    COST["cost per advice"]
  end
  MAE --> K
  BIAS --> K
  CAL --> K
  K --> RISK
  K --> EURO
  RISK --> MOVED
  EURO --> ROI
  MOVED --> ROI
  LAT -. limit for every model choice .-> MAE
  COST --> ROI
```

## Definitions

| Metric | Kind | Definition | Unit | Direction | Role | Limit | Source |
|---|---|---|---|---|---|---|---|
| MAE per hotel night | ML | mean \|Σ probabilities − real cancellations\| per hotel night | cancellations | lower | **optimise** | < rule of thumb (gate) | `evaluation.csv`, `assess()` |
| bias, predicted/real | ML | mean (expected − real); Σ expected / Σ real | cancellations; ratio | close to 0; to 1 | diagnosis | predicted/real per hotel between 0.8 and 1.25 (gate) | `evaluation.csv` |
| AUC, Brier, ECE | ML, per booking | ranking, error of the probability, calibration per hotel | — | higher; lower; lower | diagnosis | AUC ≥ 0.60 (gate) | `evaluation.csv`, `calibration.csv` |
| too many | policy | share of nights with fewer cancellations than k | % | lower | **limit** | ≤ 20 % per hotel (gate on the validation) | `evaluation.csv` |
| too many on full nights (`too_many_full`) | policy | the same, only nights that were fully booked | % | lower | diagnosis | — | `evaluation.csv` |
| too many when overbooking (`too_many_k_pos`) | policy | the same, only nights with k > 0 | % | lower | diagnosis | — | `evaluation.csv` |
| shortage | policy | max(k − real, 0): rooms too many, mean, p95, max | rooms | lower | diagnosis | — | `evaluation.csv` |
| € per full night | business | euro proxy: r × adr per extra room filled − w × adr per guest moved | € | higher | **business metric** | — | `evaluation.csv` |
| guests moved | business | guests moved to another hotel per full night | guests | lower | guardrail | — | `evaluation.csv` |
| net € per month | business | gross − infrastructure − maintenance, under scenarios | € | higher | estimate | — | `business/roi.csv` |
| p95 latency | software | `POST /advice`, normal portfolio, warm, 1 vCPU / 1 GiB | ms | lower | **limit** | ≤ 1,000 ms (gate and CI) | `software/summary.csv` |
| cold start | software | container start → first answer | s | lower | limit | ≤ 60 s | `serving/` |
| cost per advice | software | CPU seconds × price | € / 1,000 advices | lower | reported | — | `serving/costs.csv` |

## From one metric to the next, measured

- **ML → business:** over 38 variants from the experiments, Spearman ρ = −0.72 (p < 0.001) between
  MAE and € per full night. The hypothesis of part 1 ("lower error, more profit") holds
  (`metric_relation.csv`, `results/figures/mae_vs_euro.png`).
- **ML → risk:** no demonstrable relation between \|bias\| and too many (ρ = 0.21, p = 0.29). The risk
  depends mostly on the season and the hotel, not on one number of the model
  ([justification.md](justification.md), section 13).
- **Software as a limit:** on this infrastructure no model of the complexity ladder reaches the limit
  (highest p95 138 ms), so it costs no MAE. It is still a gate in `src/train.py` and in the CI, so
  that a slower model or a slower implementation is not published unnoticed.
- **Business under assumptions:** the added value compared with the rule of thumb depends on how full
  the night is on the decision date ([business_roi.md](business_roi.md)).
