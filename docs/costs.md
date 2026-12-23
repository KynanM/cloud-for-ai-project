# Cost per advice

Lesson 06 p. 15: cost is the cost per inference, plus people and the rest. Assignment part 3: what
would this cost with a hundred times more traffic? Calculation: `python -m benchmarks.costs`
(`results/serving/costs.csv`, `costs.json`).

| | Source | Value |
|---|---|---|
| CPU per advice | **measured** (cgroup of the container, 1 vCPU / 1 GiB, 210 requests) | 0.071 CPU s |
| latency per advice (p50) | **measured** | 70 ms |
| idle container | **measured** (60 s without requests) | 48 CPU s per hour |
| power of a busy core | **assumed** | 15 W |
| electricity | **assumed** | 0.30 € per kWh |
| Cloud Run, request-based, tier 1 | **price list** (cloud.google.com/run/pricing, 19 November 2026) | $0.000024 per vCPU s, $0.0000025 per GiB s, $0.40 per million requests; free per month 180,000 vCPU s, 360,000 GiB s, 2 million requests |

| Scenario | Requests per day | Local, € per month | Cloud Run, € per month (without / with free tier) | Render (free instance) |
|---|---|---|---|---|
| today (one batch per day, both hotels) | 1 | 0.04 | 0.00006 / 0 | 0 € |
| **100× more traffic** | 100 | 0.04 | 0.006 / 0 | 0 € |
| breaking point of one container (0.5 vCPU) | ~176,000 | 0.51 | 10.9 / 5.3 | — |

Locally the idle time is most of the cost: the container runs all day for one request. A scheduled
batch job costs nothing in between (`results/serving/batchjob.csv`). With 100× more traffic nothing
really changes: on Cloud Run the cost stays below one cent per month, and one container keeps up
easily. Only far beyond the breaking point would horizontal scaling be needed (four containers behind nginx: 8
requests per second within the limit).

The real cost is people: maintenance and retraining (assumed 4 to 16 hours per month,
[business_roi.md](business_roi.md)).
