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

## Drie verschillende stappen

| Stap | Opdracht | Resultaat |
|---|---|---|
| **trainen** | `python -m src.train` | `models/model.joblib`, `advies.json`, `manifest.json`, alleen als alle poorten gehaald zijn |
| **publiceren** | `python -m src.serving.publiceer` | een nieuwe versie in de MLflow-registry; als de poorten gehaald zijn de alias `kampioen` erop, en de kampioen gekopieerd naar `models/actief/` |
| **starten** | `uvicorn`, Docker of compose | een API die `models/` laadt |

`models/` is het laatst getrainde model. `models/actief/` is het gepubliceerde. Beide
worden niet gecommit. Het image gebruikt geen van beide: het traint zelf, tijdens de build.

## Publiceren en terugdraaien

```bash
python -m src.serving.publiceer
```

```bash
python -m src.serving.publiceer --lijst
```

```bash
python -m src.serving.publiceer --versie 3
```

De eerste registreert en publiceert, de tweede toont alle versies met hun poorten, de derde zet
de alias terug naar versie 3 en exporteert die (rollback).

**Wat de export garandeert.** Het model wordt eerst volledig naar `models/actief.tmp/` gekopieerd
en gecontroleerd. Een download die halverwege stopt, laat de vorige versie dus staan. Daarna volgen
twee hernoemingen (`actief` → `actief.oud`, `actief.tmp` → `actief`). Stopt het proces precies
daartussen, dan ontbreekt `models/actief/` even en staat de vorige versie in `models/actief.oud/`.

### Waar MLflow zijn gegevens bewaart

Drie plaatsen, die niets met elkaar delen:

| Waar | Opslag | Ingesteld door |
|---|---|---|
| lokaal | `mlflow.db` (SQLite) in de projectmap, artefacten in `mlartifacts/` | standaard in `src/serving/tracking.py` |
| CI | `file:./mlruns` | `MLFLOW_TRACKING_URI` in `ci.yml` |
| compose | een MLflow-server op <http://127.0.0.1:5000>, met een eigen volume | `compose.yaml` |

`src.serving.publiceer` gebruikt de lokale SQLite, tenzij je `MLFLOW_TRACKING_URI` zet. Wil je de
compose-server gebruiken, test dan eerst dat registreren, terugvinden en exporteren werken: de
artefactopslag van de server moet ook bereikbaar zijn, niet alleen de URL.

## Docker

```bash
docker build -t overboeking:lokaal .
```

```bash
docker run --rm -p 8000:8000 overboeking:lokaal
```

Het image (`Dockerfile`): Python 3.13 slim, alleen de runtime-pakketten, niet als root. Het model
wordt getraind in de bouwstap. Het image zet JSON-logs en één rekenthread. 
Het heeft geen MLflow en geen internet nodig.

`benchmarks/Dockerfile.enkel` is een bewuste vergelijking (één stap, alle pakketten, ±2,8 GB) voor
[softwaremetric.md](softwaremetric.md); niet gebruiken om uit te rollen. Bouwen vanuit de
projectmap: `docker build -f benchmarks/Dockerfile.enkel -t overboeking:enkel .`

## Compose: API, MLflow, batchjob, schalen

```bash
docker compose up -d
```

start de API (0,5 vCPU, 512 MB) en de MLflow-server. De API krijgt een **willekeurige vrije poort**
op je machine (`127.0.0.1::8000` in `compose.yaml`), dus niet per se 8000. Vraag ze op:

```bash
docker compose port api 8000
```

De dagelijkse batch, met invoer in `invoer/` en uitvoer in `uitvoer/`:

```bash
docker compose --profile job run --rm advies-job invoer/vandaag.csv --uitvoer uitvoer/advies.csv
```

Vier API-containers achter nginx, op poort 8080:

```bash
docker compose --profile schaal up -d --scale api=4
```

De API-logs komen in `logs/api.log`; controleer ze met `python -m src.serving.monitoring controleer`
([gebruik.md](gebruik.md#monitoring)).

**Twee verschillende infrastructuren.** De softwaremetriek (p95 ≤ 1 000 ms) is gemeten op 1 vCPU
en 1 GiB (`configs/benchmark.yaml`). Compose begrenst de API lokaal op 0,5 vCPU en 512 MB: de
kleinste combinatie die de grens nog haalt (`resultaten/serving/sizing.csv`).
