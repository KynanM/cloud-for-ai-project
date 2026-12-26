# Deel 3: deployment

Overboeken per hotel-nacht op basis van annulatiekansen.

Kynan Melsens, bachelor in de toegepaste informatica. Cloud for AI, docent Elias Cappon, academiejaar 2026-2027.

**Publieke URL:** <https://cloud-for-ai-project.onrender.com> (documentatie op `/docs`)\
**Repo:** <https://github.com/KynanM/cloud-for-ai-project>

Tenzij anders vermeld komen de cijfers uit twee metingen op de live dienst op 23 december 2026 (commit `a59a5d0`).

## 1. Toegang

De gebruiker stuurt één verzoek per nacht, met alle boekingen die 30 dagen vooraf nog actief zijn. Het antwoord geeft per hotel het verwachte aantal annulaties en het advies k, het aantal extra kamers:

```
POST /advice
{"night": "2017-04-01", "as_of": "2017-03-02", "bookings": [{"hotel": "City Hotel", "lead_time": 63, ...}, ...]}

200  {"advice": [{"hotel": "City Hotel", "expected": 37.134, "k": 26, ...}, ...], "latency_ms": 1141.74, ...}
```

- **Zelf proberen:** op `/docs` staat een voorbeeld klaar. Kies *POST /advice*, *Try it out* en *Execute*.
- **Foute invoer** geeft een 422 met het veld en de reden, nooit een stacktrace (live getest).
- **Andere adressen:** `/health` toont welke versie draait, `/probabilities` geeft de kans per boeking.
- **Beveiliging:** de dienst heeft geen secrets nodig, dus er staan er geen in de repo of het image. Er is ook geen login. Voor een echt hotel zou ik die toevoegen.

## 2. Inferentiemodus: batch

Batch betekent: alle boekingen van een nacht samen berekenen, op een vast moment, vóór iemand het advies nodig heeft. Dat past hier:

- **De input bestaat vooraf.** Dat is de vraag uit les 6. De boekingen staan al in het hotelsysteem.
- **Niemand hoeft te wachten.** De beslissing valt 30 dagen vooraf. Eén berekening per nacht volstaat, zoals in deel 1.
- **k hangt af van alle boekingen samen**, niet van één boeking.

**De driehoek uit les 6.** Van latency, doorvoer en kost kies je er twee. Ik kies doorvoer en kost, en geef latency op. Lokaal duurde een nacht van 358 boekingen 187 ms in één keer, tegenover 31,6 s met één aanroep per boeking (`results/software/mode.csv`). De volledige batchjob duurde 3,9 s, ver onder de 60 s uit deel 1 (`results/serving/batchjob.csv`).

**Waarom dan toch een endpoint?** De opdracht vraagt een URL. Annuleert er op de beslisdag zelf nog een boeking, dan kan de revenue manager het advies er opnieuw opvragen. In deel 2 ging ik ervan uit dat die altijd op het antwoord wacht. Dat geldt nu alleen nog bij zo'n nieuwe aanvraag, en daarvoor dient de grens van 1.000 ms. Batchjob en endpoint gebruiken dezelfde functie, `run_job()` in `src/predict.py`.

**De planning.** GitHub Actions is ingesteld om het advies elke nacht te berekenen en 90 dagen te bewaren (`nightly.yml`). De eerste twee geplande runs, op 24 en 25 december, lukten, maar GitHub startte ze zeven uur te laat. Met 30 dagen marge stoort dat niet. De dataset stopt in 2017, dus de invoer is een voorbeeldbestand en het advies is telkens hetzelfde. Een echt hotel levert de boekingen van die nacht aan en bewaart de adviezen in een database.

## 3. Latency en kost

Ik mat de p95-latency uit deel 2 opnieuw op Render, met 31 verzoeken:

| | Mediaan | p95 |
|---|---|---|
| In de dienst: van boekingen tot advies k | 431 ms | **575 ms** |
| Bij de oproeper: ook netwerk, JSON en loggen | 1.094 ms | **1.282 ms** |

**Haal ik de grens van 1.000 ms?** Volgens de definitie uit deel 2, van boekingen tot advies k: ja. Over het hele pad, de strengste maat in `configs/benchmark.yaml`: nee, 282 ms te traag. Die maat gold voor een machine met 1 processorkern, en de gratis machine van Render heeft er 0,1 (labo 9). In deel 2 mat ik 259 ms op 0,5 kern en besliste de grens dus niets. Op Render knelt ze wel. Voor de batch stoort dat niet, want dan wacht niemand.

**Waar gaat de tijd naartoe?** Bij 16 verzoeken met 358 boekingen was de mediaan in de dienst 396 ms: 151 ms voor de controle van de invoer, 103 ms voor het voorspellen en 94 ms voor het optellen per nacht. Daarbuiten ging nog bijna 600 ms verloren. Een klein deel daarvan is het netwerk (`/health` antwoordt in 46 ms), de rest vermoedelijk het lezen van de JSON en het schrijven van 358 logregels (niet apart gemeten).

**De koude start.** Na 15 minuten zonder verkeer slaapt de dienst. Het eerste verzoek daarna wacht tot hij wakker is: 32 seconden in mijn test op 26 december, en hoogstens 70 seconden op 23 december.

**Honderd keer meer verkeer** is 100 verzoeken per dag in plaats van één. Dat is minder dan twee minuten rekenwerk. Render geeft 750 gratis uren per maand, en een maand telt er hoogstens 744. Met één gratis dienst blijft de kost dus 0 euro. Zonder slaapstand kost de kleinste machine 7 dollar per maand (render.com/pricing, 23-12-2026).

## 4. Locatie en schaling

De dienst draait in de cloud, bij Render in Frankfurt. Mijn eigen pc (on-premises) is niet altijd bereikbaar. Het toestel van de gebruiker (edge) past niet, want het advies heeft alle boekingen samen nodig. Ik koos een Europese regio omdat ze dicht bij de gebruiker ligt en omdat echte boekingen persoonsgegevens kunnen bevatten. In deel 1 en 2 noemde ik Hugging Face. Dat vraagt nu een betalend abonnement voor een Docker-dienst, en Render is de weg uit les 9. Verandert Render zijn voorwaarden, dan verhuis ik het Docker-image naar een ander platform.

**Wat als het druk wordt?** Ik liet 1 tot 8 oproepers tegelijk een advies vragen, telkens 16 verzoeken:

| Oproepers tegelijk | Adviezen per seconde | p95 in de dienst | p95 bij de oproeper |
|---|---|---|---|
| 1 | 1,01 | 552 ms | 1.137 ms |
| 2 | 0,89 | 973 ms | 2.502 ms |
| 4 | 0,81 | 2.374 ms | 5.782 ms |
| 8 | 0,77 | 4.629 ms | 12.969 ms |

**De latency breekt eerst.** Alle 64 verzoeken kregen een antwoord, maar de dienst haalt nooit meer dan ongeveer één advies per seconde. De processor is de flessenhals. De oplossing is meer machines naast elkaar: lokaal hield één container 2 verzoeken per seconde binnen de grens, en twee containers 8 (`results/serving/load.csv`). Gratis laat Render maar één machine toe.

**Een zwak punt.** Op 23 december werd de dienst een keer niet wakker uit de slaapstand, en opnieuw deployen loste het op. De oorzaak ken ik niet. Daarna werd hij telkens vanzelf wakker, ook op 26 december. In echt gebruik neem ik een machine zonder slaapstand.

## 5. Monitoring

**Dienst.** Elke voorspelling is één logregel met de invoer, de kans, de latency en de modelversie. Het logboek van de meting telt **10.718 voorspellingen** in 31 verzoeken, zonder fouten. De mediaan van de latency is 431 ms, en de traagste 5 % duurt langer dan 575 ms.

**Model.** De voorspelde kans op annulatie heeft mediaan 0,10, en 90 % ligt tussen 0,02 en 0,27. Het advies k heeft mediaan 11 kamers, en 90 % ligt tussen 5 en 23.

**Wat ik pas later weet.** De MAE per hotel-nacht en de euro per volgeboekte nacht vragen het echte aantal annulaties. Dat ken ik pas op de nacht zelf, **30 dagen na het advies**.

**Drift.** Mijn detector vergelijkt zes kolommen van een verzoek met de trainingsdata, via de PSI.

- *De verschuiving:* het boekingssysteem stuurt na een update de prijs per verblijf in plaats van per nacht. Dat is realistisch, en de invoercontrole laat het door.
- *De drempel:* de vuistregel uit les 10 (0,25) werkt niet, want één gewone nacht wijkt altijd af van een heel jaar. Elke kolom krijgt daarom 1,5 keer de hoogste waarde van een gewone nacht in de validatieperiode, met 0,2 als minimum. Voor de prijs is dat 3,26. Een strengere drempel (95e percentiel) gaf alarm op 37 van de 153 testnachten. Ik koos dus na het zien van de testnachten, en dat maakt de drempel minder zeker.
- *De uitvoer:* alleen het verschoven verzoek geeft alarm. Dezelfde nacht met de juiste prijs scoort 0,60.

```
"drift": [{"alert": "drift in adr", "value": 6.8945, "threshold": 3.2556, "requests": 1}]
```

**Waar het logboek hoort.** Het bestand op Render verdwijnt bij elke deploy en slaapstand. Het dashboard bewaart de regels maar 7 dagen, en de afloop ken ik pas na 30. Boven 6.000 regels per minuut laat Render er ook vallen: bij de drukteproef ontbraken 7 van de 65 verzoeken. Ik zou elke voorspelling daarom in een database buiten de dienst bewaren en later naast de echte annulaties leggen.

## 6. Een rode run hield een deploy tegen

Ik haalde bewust de regel weg die een lege lijst weigert (pull request 19). De dienst gaf dan een 500 in plaats van een 422, en op `main` faalden de tests en de controle van het image. Render deployde die commit (`bb2a1ef`) niet.

![Figuur 1. De rode run op main: de jobs test en image faalden.](rode-run-main.png)

![Figuur 2. Render na de rode run: commit a59a5d0 is nog live.](render-vorige-commit.png)

## Bijlage: gebruik van AI

**Welke tool.** Claude van Anthropic, via Claude Code, met toegang tot mijn repo, mijn Render-dashboard en mijn computer.

**Waarvoor**

- Code: het loggen van elke voorspelling, het monitoringrapport, de Dockerfile, de workflow en de tests.
- Uitvoeren: de dienst instellen op Render en de twee metingen draaien.
- Tekst: de documentatie in de repo en een eerste versie van dit rapport.

**Wat ik zelf besliste.** Alle beslissingen nam ik zelf. AI was mijn hulpmiddel: ze stelde plannen op, en ik besliste of we een plan uitvoerden en hoe we het aanpakten. Ik gebruikte AI om efficiënt goede code te schrijven, niet om zomaar iets te laten genereren.

**Hoe ik controleerde.** Ik bekeek wat de AI gemaakt had en wat er gemerged werd. Ik ging ook na of ze het plan volledig had uitgevoerd, met bewijs erbij. Een voorbeeld: de AI stelde voor om de inferentiemodus online te noemen. Ik legde dat naast les 6 en de feedback van de docent op deel 1, en koos voor batch.

**Wat er misging**

- De eerste deploy mislukte op mijn eigen latencygrens: 2.675 ms in de build. De build gebruikte meer rekendraden dan de dienst zelf. Nu gebruiken beide er één.
- Na het vertalen van de code naar het Engels stonden er in de documentatie nog commando's die niet meer werkten.
