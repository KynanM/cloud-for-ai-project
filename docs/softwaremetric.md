# The software metric

What is measured, why, on which infrastructure, and against which limit. The limits are in
[`configs/benchmark.yaml`](../configs/benchmark.yaml) and were fixed **before the first measurement**:
the commit that adds this file and that config comes before the first commit with `results/software/`
in the git history. That shows that no limit was chosen afterwards.

## From part 1 to now

The project proposal of part 1 said (translated): *"Latency of the daily calculation: finished within
60 seconds. Nobody waits for the answer, because the decision is made 30 days in advance."*

That metric was weak, for four reasons:

| Part 1 | Problem | Now |
|---|---|---|
| "finished within 60 s" | no percentile: one measurement says nothing about the spread | p95 over 200 warm requests, plus p50 and max |
| no infrastructure | a time without a machine cannot be compared | 1 vCPU, 1 GiB, 1 thread (container) |
| never measured; only `predict_proba()` was timed | lesson 06 p. 13: usually the time is not in the model | the whole path, with the time per phase |
| 60 s is always met | a limit that is never reached decides nothing | p95 ≤ 1,000 ms is the limit for every model choice (lesson 06 p. 23) and a release gate |

Lesson 06 p. 26: change your question before you build, not after. The metric was changed before the
API of part 3 was built.

## Definition

**Primary (guarding):** the **p95 latency of one advice request** (`POST /advice`), for one advice
night and both hotels, with the normal workload, warm (model already loaded), on the reference
infrastructure.

**System boundary** (lesson 06 p. 13, measured over the whole path):

```
send request → read JSON → schema (Pandera) → scope and decision contract → predict
→ add up per hotel night → advice k → send answer
```

As long as the API was not there yet (phase 2), the same core was measured without HTTP (`core`), and
the full process from the command line (`cli`). The difference between `http` and `core` is the cost of
the transport and the (de)serialisation.

| Target | What it measures | How |
|---|---|---|
| `http` | the whole path: the primary metric | `POST /advice` to the container, 10 warm-up + 200 measured |
| `core` | the same path without HTTP | `run_job()` in the same process, 10 warm-up + 200 measured |
| `cli` | a new Python process: imports, loading the model, reading, writing | `python -m src.predict`, 30 times |
| `cold_start` | container start → first successful answer | `docker run`, polling `/health`, first `POST /advice`, 20 times |

A new Python process is not a cold start of a container. Both are measured separately.

## Limits (SLO)

| Metric | Limit | Why |
|---|---|---|
| **p95 latency, normal workload** | **≤ 1,000 ms** | The revenue manager asks for the advice and waits for the answer: a human in the loop, AI assistance (lesson 06 p. 24). Around one second an interaction still feels smooth [NOT IN THE COURSE, my own addition: a rule of thumb from the usability literature]. The percentile instead of the average: one slow request in twenty is what the user remembers |
| cold start | ≤ 60 s | The number from part 1, now used where it really matters: a restarted container or a sleeping service on Render |
| share of 5xx under load | 0 % | Assignment part 3: an error gives a clean message, not a crash |
| invalid output | 0 | Every advice validates against `schema.ADVICE` |
| peak RSS, normal workload | ≤ 1,024 MB | The reference infrastructure. Memory is the first thing to break with larger batches |
| 10,000 bookings | not out of memory | About 40 times the normal portfolio: the question "a hundred times more traffic" as batch size |

**Why latency is the guarding metric and not throughput:** with 2 hotels and one advice per day,
throughput is never the bottleneck, not even with 100 times more traffic (200 advices per day).
Throughput is measured, to know where one container breaks.

**Role in the model choice** (lesson 06 p. 23): the ML metric (MAE per hotel night) is optimised; the
p95 latency is the limit. A more complex model is only allowed if it stays within the limit (complexity
ladder, `results/audit/complexity.csv`).

## Infrastructure

| | |
|---|---|
| Reference | container with `--cpus=1 --memory=1g`, `OMP_NUM_THREADS=1` (also `OPENBLAS_`, `MKL_`) |
| Machine | the desktop in `results/software/raw_runs.csv` (columns `platform`, `cpu_model`) |
| Without a container | locally with the same thread limits, for `core` and `cli` as long as Docker is not used; recorded in every raw row |

The free instance on Render (0.1 CPU, 512 MB) is under [The public URL on Render](#the-public-url-on-render).

## Workloads

Every workload is a valid portfolio for the advice night of 15 May 2017 (test period, so never used to
choose anything): bookings that are active on their decision date, without a label. The size of
"normal" was not chosen but measured: the median of the real portfolio of one night over all nights of
the test period. See `results/software/workloads.json` and `benchmarks/workloads.py`.

## Measurements

Source: `results/software/summary.csv` (session `phase1`, code of commit `99a932b`) and
`raw_runs.csv`. Machine: Windows 11, Intel Core (12 logical cores), 16 GB; `OMP_NUM_THREADS=1`, without
a CPU or memory limit (the container with 1 vCPU / 1 GiB follows in phase 5). Boosting, the published
model. p95 with a 95 % bootstrap interval.

### The core (`run_job()`, without HTTP), 10 warm-up + 200 measured

| Workload | Bookings | Booking nights | p50 (ms) | p95 (ms) [95 % interval] | max (ms) | Share of predicting | Peak RSS (MB) | Failed / invalid |
|---|---|---|---|---|---|---|---|---|
| smoke | 76 | 321 | 60 | 72 [70–75] | 115 | 20 % | 190 | 0 / 0 |
| **normal** | **358** | **1,478** | **64** | **73 [71–78]** | 107 | 23 % | 191 | 0 / 0 |
| short stay | 358 | 602 | 63 | 74 [70–75] | 80 | 23 % | 192 | 0 / 0 |
| long stay | 358 | 2,952 | 62 | 76 [72–78] | 94 | 23 % | 193 | 0 / 0 |
| 10,000 | 10,000 | 40,990 | 178 | 199 [195–203] | 219 | 58 % | 216 | 0 / 0 |
| 100,000 | 100,000 | 413,977 | 1,292 | 1,368 [1,355–1,381] | 1,414 | 76 % | 393 | 0 / 0 |

### A new process (`python -m src.predict`), 30 times

| Workload | p50 (ms) | p95 (ms) | Peak RSS (MB) |
|---|---|---|---|
| normal | 2,763 | 2,845 | 185 |
| 10,000 | 2,956 | 3,090 | 208 |
| 100,000 | 4,908 | 5,058 | 350 |

![Where the time goes: median time per phase of the core, per workload](../results/figures/software_phases.png)

![Latency against the number of booking nights, core and new process (log-log)](../results/figures/software_scale.png)

### What this says

- **The core stays far within the limit:** p95 73 ms on the normal portfolio, one fourteenth of
  1,000 ms. That is a lower bound for the primary metric: HTTP and JSON still come on top (phase 2), and
  the container with 1 vCPU (phase 5).
- **Where the time goes** (assignment part 3): with a normal portfolio, predicting is only 23 % of the
  core; the rest is validation (schema, scope), aggregation and advice. Only at 100,000 bookings does the
  model become the largest item (76 %). Lesson 06 p. 13 says the same: usually the time is not in the
  model.
- **A new process costs about 2.8 s**, almost all of it starting up: loading Python, pandas and
  scikit-learn and reading the model. That is the argument to keep the model loaded in a running service
  instead of starting a process per request (mode, `docs/optimalisaties.md`).
- **Scaling:** from 358 to 100,000 bookings (×280), the core goes from 73 to 1,368 ms (×19) and the
  memory from 191 to 393 MB. Far within 1 GiB: no risk of running out of memory with 100× as much traffic
  in one batch.

### The three models ("Is 1 % worth it?", lesson 06 p. 22)

Session `software_models_…` in `summary.csv`, `results/software/software_models.csv`.

| Model | MAE validation | € per full night | Core p95 (ms) | New process p95 (ms) | Model (KB) | Learning (s) |
|---|---|---|---|---|---|---|
| rule of thumb | 6.36 | 328 | 66 | 2,918 | 1.6 | 0.01 |
| logreg | 5.77 | 331 | 68 | 3,237 | 5.1 | 1.40 |
| **boosting** | **4.72** | **480** | 75 | 3,023 | 79 | 0.81 |

Boosting is 7–9 ms slower than the other two on the core: 1 % of the limit. For 25 % less error than the
rule of thumb and 150 € more per full night, that "1 %" is worth it. The rule fixed in advance (lowest
MAE within the limit) chooses boosting.

### The primary metric: `POST /advice` over HTTP (phase 2)

Session `phase2_http`: `uvicorn src.serving.api:app` on the same machine, one worker, 10 warm-up + 200
measured, the whole path including JSON and Pydantic.

| Workload | Bookings | p50 (ms) | **p95 (ms)** [95 % interval] | max (ms) | Failed / invalid | Within the limit |
|---|---|---|---|---|---|---|
| smoke | 76 | 68 | 80 [77–82] | 161 | 0 / 0 | — |
| **normal** | **358** | **77** | **91 [87–96]** | 98 | 0 / 0 | **yes (≤ 1,000 ms)** |
| short stay | 358 | 78 | 91 [89–96] | 181 | 0 / 0 | — |
| long stay | 358 | 78 | 88 [86–90] | 94 | 0 / 0 | — |
| 10,000 | 10,000 | 375 | 436 [416–465] | 508 | 0 / 0 | — |

With a normal portfolio, HTTP and JSON cost about 18 ms on top of the core (p95 91 against 73 ms). With
10,000 bookings it weighs more (436 against 199 ms): Pydantic validates every booking, and it is
converted from JSON to a table. Even with 100× the portfolio of one hotel, the request stays under the
limit.

### The primary metric on the reference infrastructure (phase 5)

In the container, `docker run --cpus=1 --memory=1g`, `OMP_NUM_THREADS=1`, 10 warm-up + 200 measured
`POST /advice` on the normal portfolio (`benchmarks/container.py`, `results/serving/container.csv`; raw
times in session `phase5_container`). Memory and CPU come from the cgroup of the container.

| Image | Size | p50 | **p95** | Cold start (p50, max of 20) | Peak memory | CPU per advice |
|---|---|---|---|---|---|---|
| **multi-stage, slim** (`Dockerfile`) | 670 MB | 70 ms | **183 ms** | 3.6 s, max 3.9 s | 152 MB | 0.07 CPU s |
| one stage, everything (`benchmarks/Dockerfile.single`) | 2,776 MB | 83 ms | 96 ms | 3.2 s, max 3.4 s | 173 MB | 0.08 CPU s |

| Limit | Measured | |
|---|---|---|
| p95 ≤ 1,000 ms | 183 ms | **met** |
| cold start ≤ 60 s | 3.6 s (max 3.9) | **met** |
| peak memory ≤ 1,024 MB | 152 MB | **met** |
| 5xx under load 0 % | 0 % up to 2 requests/s per container | **met** |
| 10,000 bookings without running out of memory | 100,000 too, even in 512 MB | **met** |

The tail (p95) is twice as long with 1 vCPU as with 2 vCPU (183 against 90 ms), with the same median: a
CPU limit of one core sometimes causes a short wait. That is far within the limit.

### Sizing

| vCPU | Memory | Threads | p50 | p95 | CPU per advice | 100,000 bookings (command line) |
|---|---|---|---|---|---|---|
| **0.5** | **512 MB** | 1 | 198 ms | **259 ms** | 0.10 s | 14.7 s, not out of memory |
| 1 | 512 MB | 1 | 70 ms | 190 ms | 0.07 s | 5.1 s |
| 1 | 1 GB | 1 | 69 ms | 150 ms | 0.07 s | 4.8 s |
| 2 | 1 GB | 1 | 68 ms | 90 ms | 0.07 s | 4.7 s |
| 2 | 1 GB | 2 | 67 ms | 124 ms | 0.09 s | 4.5 s |
| 2 | 2 GB | 2 | 67 ms | 85 ms | 0.09 s | 4.6 s |

Decision rule: the smallest combination that stays within the limit and does not run out of memory at
10,000 bookings. That is **0.5 vCPU and 512 MB**; those limits are in `compose.yaml`. Lesson 06 p. 16: if
the throughput may drop, take a smaller instance. Two threads instead of one give no consistent gain
(p95 124 against 90 ms with 2 vCPU) and cost 30 % more CPU, so it stays at one thread.

![CPU per advice against p95, per infrastructure](../results/figures/sizing_pareto.png)

### What happens under load

See [optimalisaties.md](optimalisaties.md) and `results/serving/comparison.csv`. One container of 0.5
vCPU handles 2 requests per second within the limit, two or four containers behind nginx 8 per second.
What breaks first is the latency (the queue grows), then the error rate (time-outs); never the memory.
100× more traffic than today is 100 requests per day: thousands of times below the breaking point.

![p95 against the load offered, 1, 2 and 4 containers behind nginx](../results/figures/serving_load.png)

### The public URL on Render

Measured on 23 December 2026 with `python -m benchmarks.live_load`: one normal night of 358 bookings, 16
requests per group (`results/serving/live_load.csv`).

| Callers at the same time | p95 inside the service | p95 for the caller |
|---|---|---|
| 1 | 552 ms | 1,137 ms |
| 2 | 973 ms | 2,502 ms |
| 4 | 2,374 ms | 5,782 ms |
| 8 | 4,629 ms | 12,969 ms |

Over the whole path, the free instance therefore does not stay within the limit of 1,000 ms, not even
with one caller. That limit was set for 1 vCPU; Render gives 0.1 for free. What that means is in
[defense.md](defense.md#the-live-service-breaks-on-latency-first).

## Limitations

- The measurements run on one desktop; another machine gives other numbers. That is why platform,
  processor, threads and limits are in every raw row.
- `core` and `cli` do not measure the network latency of a public host; that is measured on Render.
- Shared CI runners are noisy; the CI gate is therefore both relative and absolute (`ci` in the config).
