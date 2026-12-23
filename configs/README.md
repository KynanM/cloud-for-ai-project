# Configs: which config belongs to which command

**For part 2 you only need `default.yaml`.** The rest belongs to the research and the software metric.

| Config | Read by | What |
|---|---|---|
| `default.yaml` | `src.train`, `src.predict`, `src.evaluate`, the API and every other command (`load_config()`) | paths, label, cleaning, features, split, rule of thumb, advice, gates, model |
| `benchmark.yaml` | `src.gates` (software gate), `src.serving.monitoring`, `src.research.robustness`, `benchmarks/` | the software metric and its limits, fixed before the first measurement |
| `roi.yaml` | `src.research.business` (ROI estimate) | the assumed amounts, separate from what was measured |
| `experiments/*.yaml` | see below, through `src.serving.tracking.load_experiment()` | per experiment the hypothesis, baseline, alternatives, metrics and decision rule, recorded before running |

## The experiments

Each file describes one experiment; the command that runs it reads the file and logs it to MLflow. An
experiment without a decision rule is refused (`src/serving/tracking.py`).

| Command | Configs in `experiments/` |
|---|---|
| `python -m src.research.robustness` | `e3_risk`, `e3b_confidence_hotel`, `e4_bootstrap`, `e5_rolling`, `e6_complexity`, `e6b_weighting`, `e7_features`, `e10_calibration`, `e12_claims` |
| `python -m src.research.business` | `e8_business`, `e8b_roi`, `e8c_relation` |
| `python -m benchmarks.software_experiments` | `e1_double_inference`, `e9_aggregation`, `artifact`, `mode`, `software_models` |

All 17 are read by a command; there is no unused config. The descriptions were written in Dutch and
translated in December 2026, after the measurements. The rules and the numbers did not change: the git
history holds the original text. How to run the experiments again:
[docs/ontwikkelen.md](../docs/ontwikkelen.md).
