# Configs: welke config hoort bij welk commando

**Voor deel 2 heb je alleen `default.yaml` nodig.** De rest hoort bij het onderzoek en de
softwaremetriek.

| Config | Gelezen door | Wat |
|---|---|---|
| `default.yaml` | `src.train`, `src.predict`, `src.evaluate`, de API en elk ander commando (`load_config()`) | paden, label, opschoning, features, split, vuistregel, advies, poorten, model |
| `benchmark.yaml` | `src.gates` (softwarepoort), `src.serving.monitoring`, `src.research.robustness`, `benchmarks/` | de softwaremetriek en haar grenzen, vastgelegd vóór de eerste meting |
| `roi.yaml` | `src.research.business` (ROI-raming) | de aangenomen bedragen, apart van wat gemeten is |
| `experiments/*.yaml` | zie hieronder, via `src.serving.tracking.load_experiment()` | per experiment de hypothese, baseline, alternatives, metrics en beslisregel, vastgelegd vóór het draaien |

## De experimenten

Elk bestand beschrijft één experiment; het commando dat het draait, leest het en logt het naar
MLflow. Een experiment zonder beslisregel wordt geweigerd (`src/serving/tracking.py`).

| Commando | Configs in `experiments/` |
|---|---|
| `python -m src.research.robustness` | `e3_risk`, `e3b_confidence_hotel`, `e4_bootstrap`, `e5_rolling`, `e6_complexity`, `e6b_weighting`, `e7_features`, `e10_calibration`, `e12_claims` |
| `python -m src.research.business` | `e8_business`, `e8b_roi`, `e8c_relation` |
| `python -m benchmarks.software_experiments` | `e1_double_inference`, `e9_aggregation`, `artifact`, `mode`, `software_models` |

Alle 17 worden door een commando gelezen; er is geen ongebruikte config. Hoe je de experimenten
opnieuw draait: [docs/ontwikkelen.md](../docs/ontwikkelen.md).
