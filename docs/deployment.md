# Deployment: Render, Docker, compose en MLflow

Voor wie het model wil uitrollen. Voor één advies op je eigen machine heb je dit niet nodig: zie
de [README](../README.md). Waarom het zo draait: [defense.md](defense.md).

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

Het image (`Dockerfile`): Python 3.13 slim, alleen de runtime-pakketten, niet als root. Het model
wordt getraind in de bouwstap. Het image zet JSON-logs en één rekenthread. 
Het heeft geen MLflow en geen internet nodig.

`benchmarks/Dockerfile.single` is een bewuste vergelijking (één stap, alle pakketten, ±2,8 GB) voor
[softwaremetric.md](softwaremetric.md); niet gebruiken om uit te rollen. Bouwen vanuit de
projectmap: `docker build -f benchmarks/Dockerfile.single -t overbooking:single .`

## Compose: API, batchjob, schalen

```bash
docker compose up -d
```

start de API (0,5 vCPU, 512 MB). De API krijgt een **willekeurige vrije poort**
op je machine (`127.0.0.1::8000` in `compose.yaml`), dus niet per se 8000. Vraag ze op:

```bash
docker compose port api 8000
```

De dagelijkse batch, met invoer in `input_data/` en uitvoer in `output/`:

```bash
docker compose --profile job run --rm advice-job input_data/today.csv --output output/advice.csv
```

Vier API-containers achter nginx, op poort 8080:

```bash
docker compose --profile scale up -d --scale api=4
```

De API-logs komen in `logs/api.log`; controleer ze met `python -m src.serving.monitoring check`
([usage.md](usage.md#monitoring)).

**Twee verschillende infrastructuren.** De softwaremetriek (p95 ≤ 1 000 ms) is gemeten op 1 vCPU
en 1 GiB (`configs/benchmark.yaml`). Compose begrenst de API lokaal op 0,5 vCPU en 512 MB: de
kleinste combinatie die de grens nog haalt (`results/serving/sizing.csv`).
