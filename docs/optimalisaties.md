# Optimisations: measured, or rejected with a reason

Lesson 06 p. 21 lists what to do "when it gets too expensive": GPU sharing, multi-model serving,
caching, compilation and a smaller model. An optimisation without a measured bottleneck is a
demonstration, not an improvement. That is why every optimisation has a hypothesis, a decision rule
fixed in advance (`configs/experiments/`), a measurement and a decision, also if the decision is
"reject".

All times: the core (`run_job()`, without HTTP), `OMP_NUM_THREADS=1`, on the desktop in
`results/software/raw_runs.csv`. Every variant has an MLflow run in the experiment with the same name
(`results/runs.csv`).

| Optimisation | Hypothesis | Measured | Decision | Evidence |
|---|---|---|---|---|
| **Predict once** (E1) | the command line predicted the same probabilities twice | normal workload: p50 284 → 211 ms (−26 %, 95 % interval of the difference −92 to −62 ms); 10,000 bookings: 1,165 → 570 ms (−51 %). Identical output | **adopted** | `e1_double_inference.csv` |
| **One night without writing out every stay** (E9) | `per_night()` writes out every stay into booking nights and only then filters on the advice night | aggregation only: normal 32 → 29 ms (p50), 100,000 bookings 466 → 250 ms. Peak memory of the aggregation: −52 % (normal), −74 % (long stays), −63 % (100,000). Latency of the whole core: within the noise (normal p95 188 → 172 ms, short stay even higher because of one outlier). Identical output (20 random cases in `tests/test_nights.py`) | **adopted** on the memory criterion (≥ 20 % lower). The gain in latency is not demonstrated: the aggregation is a small part of the core. *Note (22 November):* since the adoption, E9 no longer replaced the right function, so a repeat would have measured the same core twice; fixed with a counter that proves per variant which aggregation ran. The figures here are from before the adoption and stay valid | `e9_aggregation.csv` |
| **Batch against online** (after lesson 07 p. 8) | every call has a fixed cost; k depends on all bookings of a night together | normal portfolio (358 bookings): batch 187 ms (p50); online, one call per booking 31.6 s (**169× slower**); online with the model loaded per request 55.5 s (**297×**). Only batch stays within the limit of 1,000 ms | **batch** | `mode.csv` |
| **Compress the model file** | smaller file, slightly slower to load | `compress=0` 254 KB, loading in a new process 3.29 s (p50); `compress=3` 79 KB, 3.49 s (+6 %); `compress=9` 72 KB, 4.79 s (+46 %). The loading itself is mostly importing scikit-learn: the file is not the bottleneck | **compress=3 adopted** (decision rule: < 10 % slower to load). Same probabilities (assert) | `artifact.csv` |
| **Compilation (ONNX, TensorRT)** | only pays off if predicting is a large part of the latency | predicting is 27–29 % of the core latency (normal workload) | **rejected**: under the threshold of 30 % fixed in advance; even 10× faster predicting then gives < 27 % gain | `artifact.csv` (`share_predict`) |
| **More threads** | more threads speed up predicting | first measurement invalid (tests ran at the same time). Again in the container with 2 vCPU: 2 threads p95 124 and 85 ms, 1 thread 90 ms; no consistent gain, but 30 % more CPU per advice | **rejected**: 1 thread | `sizing.csv` |
| **GPU** | — | CPU p95 of the core far below the limit of 1,000 ms (see [softwaremetric.md](softwaremetric.md)); a tree model on hundreds of rows gains nothing from a GPU. Lesson 06 p. 15: a GPU that is never switched off is the most expensive mistake in this course | **rejected** | `summary.csv` |
| **Quantization, pruning** | smaller, faster model | the model is 79 KB and predicting is < 30 % of the latency; there is nothing to gain that matters for the limit | **rejected** with the same figure as compilation | `artifact.csv` |
| **Caching** (keep the model loaded) | loading the model per request costs more than predicting | online with loading per request 55.5 s against 31.6 s without (normal portfolio, one call per booking). The API loads the model once at startup | **adopted** (API) | `mode.csv`, `src/serving/api.py` |
| **Feature selection / smaller model** | fewer features or a simpler model is faster | see the complexity ladder and the conservative feature set in [justification.md](justification.md) | see there | `complexity.csv` |
| **Smaller image** (multi-stage, slim) | less to download and store | 670 MB against 2,776 MB (4.1× smaller), building 62 against 129 s; latency and cold start equivalent (p50 70 against 83 ms, cold start 3.6 against 3.2 s) | **adopted** | `container.csv` |
| **Smaller instance** (lesson 06 p. 16) | the limit leaves room | 0.5 vCPU / 512 MB: p95 259 ms, 100,000 bookings without running out of memory | **adopted** in `compose.yaml` | `sizing.csv` |
| **Scaling horizontally** (lesson 06 p. 19) | more containers, more throughput | one container (0.5 vCPU) handles 2 requests/s within the limit, two or four behind nginx 8/s. Today it is 1 request per day | **possible, not needed** | `load.csv` |
| **Batch job against service** | one job per morning costs nothing in between | job (new container): 3.9 s per advice; service: 0.07–0.2 s, but it is always on (0.04 € per month) | **both**: service for the API, job for the daily schedule | `comparison.csv`, `batchjob.csv` |

![Batch, online and loading the model per request, normal portfolio](../results/figures/mode.png)
