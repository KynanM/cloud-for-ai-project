# Deployment: Render, Docker, compose en MLflow

For people who want to deploy the model. For one advice on your own machine you do not need this: see
the [README](../README.md). Why it runs this way: [defense.md](defense.md).

## Render (the public URL)

Render builds the `Dockerfile` from GitHub. The build trains the model with `python -m src.train`;
if a quality gate fails, the build fails and the previous version stays live. MLflow and secrets
are not needed.

Create the service once, in the [Render dashboard](https://dashboard.render.com) under
*New → Web Service*:

| Setting | Value |
|---|---|
| Source | this GitHub repository, branch `main` |
| Language | Docker, Dockerfile path `./Dockerfile` |
| Region | Frankfurt (EU Central) |
| Instance type | Free |
| Environment variable | `PORT` = `8000` |
| Health check path | `/health` |
| Auto-Deploy | After CI Checks Pass |

After every merge to `main`, GitHub Actions runs the jobs `test` and `image`. Render deploys only if
both are green. `GET /health` shows the commit that is live. To roll back: *Events → Rollback*.

A free instance sleeps after 15 minutes without traffic and loses its disk at every deploy, restart
and sleep. The first request after that takes about a minute.

## Train and compare locally

```bash
python -m src.train              # models/, only if every gate passes
python -m src.serving.registry   # one MLflow run per model, the chosen one in the registry
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`models/`, `mlflow.db` and `mlruns/` are not committed. The image uses none of them: it trains
during its own build. To move the alias `champion` back to an older version, open *Models* in the
MLflow interface. That changes nothing on Render: there you use *Events → Rollback*.

## Docker

```bash
docker build -t overbooking:local .
```

```bash
docker run --rm -p 8000:8000 overbooking:local
```

The image (`Dockerfile`): Python 3.13 slim, only the runtime packages, not as root. The model is
trained in the build stage. The image sets JSON logs and one compute thread. It needs no MLflow and no
internet.

`benchmarks/Dockerfile.single` is a deliberate comparison (one stage, all packages, about 2.8 GB) for
[softwaremetric.md](softwaremetric.md); do not deploy it. Build it from the project folder:
`docker build -f benchmarks/Dockerfile.single -t overbooking:single .`

## Compose: API, batch job, scaling

```bash
docker compose up -d
```

starts the API (0.5 vCPU, 512 MB). The API gets a **random free port** on your machine
(`127.0.0.1::8000` in `compose.yaml`), so not necessarily 8000. Ask which one:

```bash
docker compose port api 8000
```

The daily batch, with input in `input_data/` and output in `output/`:

```bash
docker compose --profile job run --rm advice-job input_data/today.csv --output output/advice.csv
```

Four API containers behind nginx, on port 8080:

```bash
docker compose --profile scale up -d --scale api=4
```

The API logs go to `logs/api.log`; check them with `python -m src.serving.monitoring check`
([usage.md](usage.md#monitoring)).

**Two different infrastructures.** The software metric (p95 ≤ 1,000 ms) was measured on 1 vCPU and
1 GiB (`configs/benchmark.yaml`). Compose limits the local API to 0.5 vCPU and 512 MB: the smallest
combination that still stays within the limit (`results/serving/sizing.csv`).
