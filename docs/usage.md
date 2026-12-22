# Gebruik: een advies vragen, de uitvoer lezen, fouten oplossen

Voor wie het project wil *gebruiken*. Installeren en trainen staat in de
[README](../README.md#zet-het-lokaal-aan). Voorbeelden gebruiken `python`; neem de Python uit je
venv (`.venv/bin/python` of `.\.venv\Scripts\python.exe`).

## Ik heb een CSV en wil advies

```bash
python -m src.predict data/new_bookings.csv --night 2017-08-15 --as-of 2017-07-16 --output advice.csv
```

| Optie | Wat | Standaard |
|---|---|---|
| `--night` | de nacht waarvoor je advies wilt (JJJJ-MM-DD) | de eerste aankomst in het bestand |
| `--as-of` | het beslismoment: precies 30 dagen vóór de nacht | aangenomen als nacht − 30 dagen, met een waarschuwing |
| `--output` | csv met het advies per hotel | niets weggeschreven |
| `--metrics-json` | json met de tijd per fase en de geheugenpiek | niets weggeschreven |
| `--config` | een andere config | `configs/default.yaml` |
| `--without-schema` | de invoer niet valideren | **alleen voor diagnose** |

Het CSV-bestand bevat de boekingen die op het beslismoment nog actief zijn, met de kolommen van de
export (zie [inputcontract.md](inputcontract.md)). Een geldig voorbeeld: `data/new_bookings.csv`.

Staat de omgevingsvariabele `OVERBOOKING_MODEL_DIR`, dan laadt ook de opdrachtregel model, advies en
manifest uit die map in plaats van uit `models/`; de eerste logregel zegt dan welke map. Uitzetten:
`Remove-Item Env:OVERBOOKING_MODEL_DIR` (PowerShell) of `unset OVERBOOKING_MODEL_DIR` (bash).

## Wat betekenen de woorden?

| Woord | Betekenis |
|---|---|
| **nacht** | de nacht waarvoor het hotel beslist hoeveel kamers het extra verkoopt |
| **as_of** (beslismoment) | wanneer het hotel beslist: 30 dagen vóór de aankomst (contract A, [besliscontract.md](besliscontract.md)). Voor één adviesnacht is dat nacht − 30 dagen |
| **kans** | per boeking: de kans dat ze nog geannuleerd wordt of een no-show wordt |
| **verwacht** | per hotel-nacht: de som van die kansen, het verwachte aantal vrijgekomen kamers |
| **k** | zoveel kamers mag het hotel extra verkopen. Gekozen zodat er met 80 % zekerheid minstens k kamers vrijkomen |
| **maximum** | de bovengrens voor k (de geschatte capaciteit) |

## Welke boekingen tellen niet mee?

Een boeking kan geldig zijn (het schema keurt ze goed) en toch buiten het **toepassingsdomein**
van het model vallen. Die boekingen tellen niet mee, en staan met hun reden in
`<output>.excluded.csv`, bijvoorbeeld `advice.csv.excluded.csv`.

| Reden | Betekenis |
|---|---|
| `non_refund` | niet-terugbetaalbaar: in de data gedraagt dit zich niet als echte boekingen |
| `adr_too_low`, `adr_too_high` | prijs per nacht 0 of minder, of 1 000 of meer |
| `zero_nights` | een verblijf van nul nachten |
| `lead_time_below_horizon` | geboekt minder dan 30 dagen vóór aankomst: op het beslismoment nog niet gekend |
| `already_arrived` | de gast is op het beslismoment al aangekomen |

De volledige regels: [inputcontract.md](inputcontract.md) en `src/scope.py`.

## Welke bestanden worden geschreven?

| Opdracht | Schrijft |
|---|---|
| `src.predict ... --output advice.csv` | `advice.csv`, `advice.csv.excluded.csv`, en een regel in `logs/predict.log` |
| `src.predict ... --metrics-json m.json` | `m.json` |
| de API | JSON in `logs/api.log` en op de console: een regel per verzoek (`"kind": "request"`) en een regel per boeking met invoer, kans, latency en modelversie (`"kind": "prediction"`) |

`src.predict` verandert niets aan het model of aan `results/`.

## Dezelfde taak via de API

Start de service (blijft draaien tot `Ctrl+C`):

```bash
python -m uvicorn src.serving.api:app --port 8000
```

| Endpoint | Wat |
|---|---|
| `POST /advice` | `{"night", "as_of", "bookings": [...]}` → advies k per hotel, uitgesloten boekingen met reden, latency |
| `POST /probabilities` | `{"bookings": [...]}` → de kans per boeking, zonder advies |
| `GET /health` | draait de service, en welk model (`run_id`, `commit`) |
| `GET /docs` | interactieve documentatie: verzoeken proberen in de browser |

Eén verzoek bevat alle boekingen van één nacht, voor beide hotels:

```bash
curl -X POST http://127.0.0.1:8000/advice -H "content-type: application/json" \
  -d '{"night": "2017-08-15", "as_of": "2017-07-16", "bookings": [{"hotel": "City Hotel", "lead_time": 45, "arrival_date_year": 2017, "arrival_date_month": "August", "arrival_date_day_of_month": 15, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2, "children": 0, "babies": 0, "meal": "BB", "country": "PRT", "market_segment": "Online TA", "distribution_channel": "TA/TO", "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0, "reserved_room_type": "A", "deposit_type": "No Deposit", "customer_type": "Transient", "agent": 9, "adr": 120.0}]}'
```

De API heeft geen MLflow-server en geen internet nodig: alleen de drie modelbestanden.

## Foutmeldingen en wat je doet

| Melding | Betekenis | Wat je doet |
|---|---|---|
| `No manifest in ... Train again with python -m src.train.` | er staat nog geen complete modelset op de verwachte plek | train eerst; bij `OVERBOOKING_MODEL_DIR`: kijk of die naar de juiste map wijst |
| `Model, advice and config do not belong together: ...` | de bestanden komen niet uit dezelfde training, of de config is sindsdien veranderd | train opnieuw met de bedoelde config. Schakel de controle niet uit |
| `Not saved. Failed gate(s): ...` (bij trainen) | het model haalt een kwaliteits- of snelheidsvoorwaarde niet | lees welke poort; `--without-gates` is alleen voor benchmarks |
| `... does not match the schema:` met een regel per controle | de invoer heeft een fout type, bereik of waarde | verbeter de kolommen die genoemd worden |
| `Contract A: the decision date is 30 days before the advice night ...` (reden `as_of_not_contract_a`) | `--as-of` past niet bij `--night` | gebruik nacht − 30 dagen, of laat `--as-of` weg |
| `No booking is within the scope of the model.` (`everything_out_of_scope`) | elke boeking werd uitgesloten | kijk naar de redenen hierboven |
| `No booking stays in the night of ...` (`no_portfolio`) | niemand verblijft die nacht | kies de juiste nacht of het juiste bestand |
| `No bookings in the request.` (`empty`) | een lege lijst | stuur minstens één boeking |
| `WARNING ... The model was not trained on agent = ...` | een categorie die het model nooit zag | een waarschuwing, geen fout: het advies wordt gegeven |

Via de API krijgt elke fout in de invoer een **422**, nooit een stacktrace:

- `{"error": "invalid input", "fields": [...]}`: een veld ontbreekt of heeft een verkeerd type;
- `{"error": "input does not match the schema", "fields": [...]}`: het schema keurt af;
- `{"error": "out of scope", "reason": "...", "message": "..."}`: buiten het besliscontract.

Elk geval staat getest in `results/software/error_behaviour.csv`.

## Omgevingsvariabelen

Voor gewoon lokaal gebruik heb je er geen nodig. Een `.env`-bestand wordt **niet** gelezen: zet
een variabele in je terminal of in Docker.

| Variabele | Waarvoor | Standaard |
|---|---|---|
| `OVERBOOKING_CONFIG` | een andere config voor de API (de CLI gebruikt `--config`) | `configs/default.yaml` |
| `OVERBOOKING_MODEL_DIR` | een andere map met model, advies en manifest | de paden uit de config |
| `OVERBOOKING_LOG_FORMAT` | `json` of `text` | `text`; het image zet `json` |
| `MLFLOW_TRACKING_URI` | waar experimenten en modelversies bewaard worden | `mlflow.db` (SQLite) in de projectmap |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | aantal rekenthreads | het image zet `1` |
| `RENDER_GIT_COMMIT` | de commit die `/health` toont | Render zet ze zelf |

## Monitoring

The figures for the report, measured on the live service:

```bash
python -m benchmarks.live https://<service>.onrender.com   # 30 normal nights and 1 shifted one
python -m src.serving.monitoring report --log render.log   # copy the lines from Logs on Render
```

`report` gives the number of requests and predictions, the median and p95 of the latency, the
distribution of the probabilities and of k, and the columns with drift.

Twee opdrachten, voor na de dagelijkse batch:

```bash
python -m src.serving.monitoring check
```

leest de API-logs van de laatste 24 uur (`--hours` voor een ander venster) en schrijft alarmen naar
`output/alerts.jsonl`: p95 boven de grens, 5xx-fouten, veel onbekende categorieën, invoerdrift per
kolom, of helemaal geen verzoeken.

```bash
python -m src.serving.monitoring labels --nights results/business/replay.csv
```

rekent achteraf, zodra de echte annulaties bekend zijn, per hotel en per vier weken uit hoe vaak
er te veel kamers verkocht werden. De csv heeft per hotel-nacht de kolommen `hotel`, `night`, `k`,
`expected` en `actual`. Let op: dit overschrijft `results/monitoring/risk_after_the_night.csv`
(gecommit). Met de replay als invoer komt er exact hetzelfde uit.
