# ADR 0001: where it runs

**Status:** accepted on 2026-11-19. Decision 2 changed on 2026-12-22: Render instead of the platform
planned in part 1. **Context:** part 3 (deployment), lesson 6 p. 18-19, lessons 9 and 10.

## Question

Where does the advice run: on my own machine, in the cloud, or on the device? And in which form:
a batch job, or a service that is always available?

## Options (lesson 6 p. 18)

| | On-premises: my own desktop | Cloud (such as Render) | On the device |
|---|---|---|---|
| Who manages it | I do | the provider | the user |
| Cost | once (the machine) + electricity | per use or per month, with a free tier | for the user |
| Latency | short network | network on top | almost zero |
| Capacity | fixed | can grow with a paid plan | little |
| Availability | only while the PC is on | without my PC | not applicable |
| Fits | developing, measuring | a public URL without my own machine | no: the advice needs all bookings of a night together, and those are in the booking system |

## Decision

1. **Local for development and controlled measurements:** MLflow, the benchmarks, the compose stack
   (`compose.yaml`: API, batch job, nginx) and the replay. The software metric needs fixed
   infrastructure (lesson 6 p. 23, step 1).
2. **The public URL on Render** (free instance, Frankfurt): Render builds the `Dockerfile` from
   GitHub, and only after a green CI. The model is trained during that build. A process on my
   desktop cannot meet the requirement of a public URL that works until after the oral exam. Why
   Render and not another platform: [defense.md](../defense.md#render-built-from-github).
3. **Form:** an API that keeps the model loaded (`POST /advice`, one night per request). The same code
   also runs as a daily batch job (`docker compose --profile job run --rm advice-job ...`), for a
   hotel that wants the advice every morning without a running service. Both were measured:
   `results/serving/comparison.csv`.

## Consequences

- The free instance sleeps after 15 minutes without traffic. The first request after that has to
  wait until the service is awake, about a minute.
- The disk of the free instance is lost at every deploy, restart and sleep. The prediction log
  therefore also goes to the console, which Render shows under Logs.
- The live model is a retraining of the same code. The commit in `/health` shows which code.
- 100 times more traffic is 100 requests per day. Locally, one container with 0.5 vCPU handles 2
  requests per second within the latency limit (`results/serving/load.csv`), so one instance is
  enough. Scaling to more containers (lesson 6 p. 19) was measured locally behind nginx.
- It is an ordinary Docker image, so it can move to another platform if Render changes its terms.
- No GPU: a tree model on hundreds of rows gains nothing from it
  ([optimalisaties.md](../optimalisaties.md)).
