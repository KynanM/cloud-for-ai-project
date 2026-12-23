# The model: data, split, models, evaluation and findings

The full explanation of the model, for people who want to know *why* it works this way. You do not
need this to run the project: see the [README](../README.md). Every choice with its options and
figures is in [justification.md](justification.md) (Dutch); this document is the continuous
explanation.

The figures below come from `results/` and are checked by `tests/test_evidence_register.py`: if a
result changes, that test fails until the text is right again.

## Data

`data/hotel_bookings.csv` is *Hotel booking demand* from Kaggle
(kaggle.com/datasets/jessemostipak/hotel-booking-demand): 119,390 bookings of a city hotel in Lisbon
and a resort in the Algarve, with arrivals between July 2015 and August 2017.

Source: Antonio, N., de Almeida, A. & Nunes, L. (2019). Hotel booking demand datasets.
*Data in Brief, 22*, 41–49. https://doi.org/10.1016/j.dib.2018.11.126. License CC BY 4.0.

It holds no names or contact details. The model does not use `country`: that column was probably
filled in after the decision date (see [Findings](#findings)).

`data/new_bookings.csv` is valid example input for a prediction: the 76 bookings that were still
active on 16 July 2017 and arrive on 15 August 2017, without their outcome. Guests who arrived earlier
and are still staying that night are not in it. In production, the export of the decision date would
hold all active bookings of that night.

### Exploration

`notebooks/01_exploratie.ipynb` justifies the choices in `src/`: what is in the data, what is broken
and what was done about it, Non Refund, the label, a leak check per column, the country, the capacity,
why cancellations per night spread wider than separate cancellations, whether segment and agent give
away the country, and whether `adr` was changed afterwards for a cancellation. The notebook itself
changes nothing in the data: everything happens in the code, so that training and predicting take the
same steps. Some findings:

- **Duplicate rows.** 27 % of the rows is an exact copy of another one. Without a booking number, that
  cannot be told apart from a second room in the same group. They stay in, and they cannot leak over
  the split: copies have the same arrival date.
- **Non Refund.** 99.4 % is marked as cancelled, 97 % is Portuguese, 97 % are groups or tour
  operators, and only 93 of the 14,587 checked out. That is not behaviour but a quirk of the export.
  They are removed.
- **Columns that are only filled in at arrival.** A parking space, another room than reserved, changes
  and special requests. Of the 3,265 active bookings with a parking space, not one is cancelled. None
  of those columns is a feature.
- **Cancellations come together.** 22 % of the late cancellations coincides with at least four
  identical bookings, with groups up to 60. That is the reason for the spread factor.
- **`adr` does not leak.** A cancelled booking keeps its booked rate: it is not set to 0 (0.4 %
  against 2.3 % for guests who checked out), and the distribution per hotel, segment and month is the
  same. Only round amounts are more common for cancellations (48 against 42 %), and the model gains
  nothing from that. `adr` stays a feature. See finding 6.

## From raw export to training set

1. **Validate** (`src/schema.py`): the CSV has to match the schema, otherwise everything stops.
2. **Clean** (`clean()` in `src/data.py`): the bookings out of scope are removed. Those are
   `Non Refund`, an `adr` of 0 or less or of 1,000 or more, and stays of zero nights.
3. **Label** (`make_label()`): only bookings that are still active 30 days before arrival. Label 1 if
   they are cancelled after that or become a no-show. That leaves 50,824 bookings, with a base rate of
   14.3 %.

The horizon and the cleaning limits are in `configs/default.yaml`.

Deliberately not a feature, because they are only known after the decision date, or probably are:
`reservation_status(_date)` (the label), `assigned_room_type`, `booking_changes`,
`required_car_parking_spaces`, `total_of_special_requests`, `days_in_waiting_list` and `country`. The
leak check per column is in the notebook, the register per column (when it is known, whether it can
change later, what was decided) is in
[docs/feature_beschikbaarheid.csv](feature_beschikbaarheid.csv), and when a label is known is in
[docs/label_beschikbaarheid.md](label_beschikbaarheid.md).

How many bookings each filter removes, per hotel and year: `results/audit/filter_waterfall.csv`.

### The schema

Two schemas: `INPUT_DATA` (a booking as the booking system exports it) and `TRAINING` (the same export
plus the final status). For each column they fix the type, the range, the allowed values and whether
it may be empty. `TRAINING` also checks the dataset as a whole: the median of `adr`, the median of
`lead_time`, and the share of cancellations and no-shows. That share has to be between 20 and 50 %; in
the export it is 37 %.

What the schema stops, and what it does not:

| Error | Stopped? | By which check |
|---|---|---|
| column renamed (`adr` → `adr_eur`) | yes | the column is missing |
| `adr` in cents | yes | `adr < 10,000` per row, and the median |
| `lead_time` in hours | yes | `lead_time` between 0 and 3 years, and the median |
| `lead_time` in weeks | only in training | the median. Per row everything stays within the range |
| everybody on `Canceled` | yes | the share of cancellations. Per row every status is valid |
| only guests who checked out, or most cancellations filtered out | yes | the share of cancellations |
| `adr` in dollars | no | too close to the euro for a fixed range |
| `adr` per stay instead of per night | no | stays within the range and the median |

What the last two would need: a comparison of the distribution with that of the training data, instead
of a fixed limit. That is drift monitoring, for part 3. When predicting, the schema only checks per
row: one booking has no median.

Without the schema, an export in cents silently gives nonsense: the example file then gets a 0.0 %
probability of cancellation, and the hotel would never overbook.

## The split: in time, by arrival date

| Part | Arrival | Bookings | Cancels | What for |
|---|---|---|---|---|
| training | 2015-07-01 to 2016-11-30 | 31,840 | 14.9 % | learn the model |
| validation | 2017-01-01 to 2017-03-31 | 4,439 | 16.6 % | choose the model, the gates, the spread factor |
| retraining | 2015-07-01 to 2017-02-28 | 35,629 | 15.5 % | learn the chosen model again |
| test | 2017-04-01 to 2017-08-31 | 13,064 | 11.5 % | measure once, only report |

A random split lets the future leak into the training: a booking of August 2017 then helps to predict
a booking of January 2017. That is why the split is by arrival date. With a random split, logistic
regression reaches an AUC of 0.756, with the split in time 0.627 (boosting: 0.797 against 0.695,
`results/audit/split.csv`). The difference points to optimism from mixing the time, and partly to
exact copies that fall on both sides of the split. With the copies kept together on one side, the
random AUC drops to 0.735 (logreg) and 0.759 (boosting): copies explain 16 % and 37 % of the
difference (`results/audit/split_duplicates.csv`). The two splits also do not measure on the same
bookings, so the whole difference cannot simply be called a leak.

Between training and validation there is an **embargo**. On 2 December you decide for 1 January. At
that moment you do not know the outcome of bookings that arrive in December, so those may not be in
the training. A no-show is only known the day after arrival, hence one extra day. The training
therefore stops on 30 November. The same holds for the retraining before the test: it stops on 28
February. The dates are in `configs/default.yaml`, `limits()` in `src/train.py` calculates the
embargo. `tests/test_split.py` checks it with the arrival dates themselves.

The model is chosen and gated on the validation. After that it is trained again on the retraining set,
because in practice the hotel would use the most recent data too, and it is measured once on the test.
Nothing is chosen on the test.

## The models

| `model.kind` | What |
|---|---|
| `rule_of_thumb` | the baseline, what the revenue manager does today (`src/baseline.py`) |
| `logreg` | logistic regression: fill in empty values, scale, one-hot encode |
| `boosting` | `HistGradientBoostingClassifier`, with the categories as categories, 100 iterations. No early stopping, because that sets apart a random piece of the training |

The **rule of thumb** takes the historical cancellation rate, per hotel × `market_segment` × class of
`lead_time` (<60, 60–120, 120–240, 240+ days). A group with fewer than 30 bookings gets the rate of the
hotel. It uses all history (`window_months: null`): on the validation that is the stronger baseline
(MAE 6.36 against 6.65 with the last 12 months). A stronger baseline makes the gate stricter.

Everything that learns something from the data is inside the pipeline, including the grouping of the
country (`country_as_group` in `src/features.py`). Raw rows from the booking system can therefore go
straight in.

### Switching model

One key in `configs/default.yaml`, and then train again:

```yaml
model:
  kind: boosting       # rule_of_thumb | logreg | boosting
features:
  use_country: false  # true: the country as PRT against the rest
```

```bash
python -m src.train
```

`src.train` trains what is in the config, and only saves it if it passes the gates.
`kind: rule_of_thumb` therefore never gets through: it cannot beat itself. To compare all models you do
not have to change the config: `python -m src.evaluate` runs them all, with and without country.

## Evaluation per hotel night

### From probabilities to advice

1. **Count per night.** A booking counts in every night of its stay. Per hotel night, the expected
   number of cancellations is the sum of the probabilities, and the variance is the sum of p × (1 − p).
   The label stays tied to the arrival: that is a simplification, measured in
   [docs/besliscontract.md](besliscontract.md). The first nights of a period share their portfolio with
   guests who arrived before the period; a night only counts if at least 95 % of its booking nights are
   in the period (`evaluation.min_coverage`). That drops 16 of the 180 nights on the validation and 11
   of the 306 on the test.
2. **Spread factor.** Bookings do not cancel independently, because a group cancels together. The
   spread is therefore multiplied by a factor per hotel and per model, estimated on the validation: the
   square root of the mean of (real − expected)² / variance, with a minimum of 1. For boosting it is
   2.5 for City and 1.5 for Resort.
3. **Advice k.** The largest number for which P(at least k cancellations) ≥ 0.80, with a normal
   approximation. There is no maximum per night (`advice.max_share: null`); the certainty itself
   protects the guest. The risk limit of 20 % does not limit the advice while predicting: it is the
   criterion used to choose the certainty on the validation (`threshold()` in
   `src/research/experiments.py`), and it is measured after the evaluation.
4. **Capacity.** The dataset does not say how many rooms there are. That is why it is the 99th
   percentile of the occupied rooms per night in the training, from all bookings that checked out. City
   comes to 226 rooms, Resort to 184. A night counts as fully booked from 95 % of the capacity.
5. **Amounts.** Every room that really comes free and that you sold extra earns r × adr. Every guest
   too many costs W × adr: you have to move that guest to another hotel. With r = 0.5 and W = 2, the
   k-th room pays off as long as P(at least k) ≥ W / (r + W) = 0.80. That is where the threshold comes
   from. This is a **euro proxy**: it is right if the night is exactly full on the decision date and
   every extra room is sold. See [docs/business_assumptions.md](business_assumptions.md).

The same function (`with_advice()` in `src/nights.py`) gives the advice in the evaluation and in
`src.predict`. What is evaluated is therefore what the hotel gets to see.

### Results

`python -m src.evaluate` writes everything to `results/`: `evaluation.csv` (per model and per hotel,
with the sensitivity for r = 0.3 or W = 3), `groups.csv`, `profit_curve.csv`, `profit_curve.png` and
`calibration.png`. `python -m src.research.experiments` adds the comparisons, the error analysis and
the sensitivity in `results/audit/`. Below, both hotels together.

Validation (Q1 2017, 164 hotel nights, of which 30 fully booked). The choice is made here. "Too many":
share of nights with fewer cancellations than k; the risk limit is 20 %.

| Model | MAE | predicted/real | € per fully booked night | guests moved per full night | too many |
|---|---|---|---|---|---|
| rule of thumb | 6.36 | 1.11 | 328 | 2.23 | **23 %** |
| logreg without country | 5.77 | 0.98 | 331 | 1.43 | 13 % |
| **boosting without country** | **4.72** | 0.90 | **480** | 0.43 | 11 % |
| logreg with country | 4.95 | 0.82 | 502 | 0.03 | 2 % |
| boosting with country | 4.58 | 0.82 | 484 | 0.00 | 2 % |

Test (April to August 2017, 295 hotel nights, of which 199 fully booked, after retraining). Only
reported:

| Model | MAE | predicted/real | € per fully booked night | guests moved per full night | too many |
|---|---|---|---|---|---|
| rule of thumb | 6.87 | 1.31 | 540 | 1.76 | **31 %** |
| logreg without country | 5.35 | 1.04 | 671 | 0.32 | 9 % |
| **boosting without country** | **5.11** | 1.07 | **715** | 0.54 | 16 % |
| logreg with country | 5.12 | 0.87 | 582 | 0.04 | 2 % |
| boosting with country | 5.39 | 1.01 | 700 | 0.23 | 9 % |

"Too many" is over both hotels together here. Per hotel, for boosting without country
(`results/evaluation.csv`): City 6 % on the validation and **22 % on the test**, Resort 16 % and 10 %.
On the test, City is therefore over the risk limit. That was measured, and not polished away
afterwards: nothing is chosen on the test.

**Chosen: boosting without country**, on the lowest MAE on the validation of the models without
country. It is also the best model without country on the test. The models with country are there for
comparison: finding 1 explains why they are not candidates. At first boosting had 200 iterations
(validation 4.87). The AUC on the training was much higher than on the validation (0.85 against 0.69);
100 iterations is demonstrably better on the validation and was adopted. One round, not a search: see
the evidence card "Hyperparameters" in [docs/justification.md](justification.md).

| AUC | validation | test |
|---|---|---|
| rule of thumb | 0.557 | 0.613 |
| logreg without country | 0.627 | 0.626 |
| boosting without country | 0.695 | 0.647 |

### The gates before saving

`python -m src.train` only saves the model if it passes **all** gates, all on the validation (never on
the test). They are in `src/gates.py`; the limits are in `configs/default.yaml` and
`configs/benchmark.yaml`.

| Kind | Gate | Why | Boosting |
|---|---|---|---|
| ML | lower MAE per hotel night than the rule of thumb | otherwise the model has no reason to exist | 4.72 against 6.36 |
| ML | AUC of at least 0.60 (`minimum_auc`) | below that, the model hardly ranks better than chance | 0.695 |
| ML | predicted/real between 0.8 and 1.25 per hotel (`gates.calibration_per_hotel`) | a sum of probabilities has to be calibrated, per hotel | |
| policy | at most 20 % of the nights with fewer cancellations than k, per hotel (`advice.risk_limit`) | an average over both hotels can hide one hotel | |
| software | p95 latency of the core for one night within 1,000 ms | the software metric is a limit | |
| software | model file of at most 50 MB (`gates.max_model_mb`) | the image and the loading stay small | |

Every gate is measured and logged, even if an earlier one already fails: the log and the manifest say
why a model was not saved. If the model passes them all, it is trained again on the retraining set,
measured once on the test, and saved. Next to `models/model.joblib` comes `models/advice.json`: the
spread factor per hotel (from the validation) and the capacity per hotel (from the training).
`src.predict` needs those for k. `tests/test_gates.py` tests the gates, `tests/test_system.py` checks
that a model that fails them leaves nothing behind.

### The manifest

Next to the model and the advice, `src.train` writes `models/manifest.json`: run, commit, sha256 of the
data, a hash of the config, the features, the training period, the certainty, the versions of the
libraries, and the sha256 of model and advice (`src/serving/manifest.py`). `src.predict` stops with a
clear message if the model or advice file is not from that run, or if the config decides differently
since the training (features, label, split, advice or model). Another profit curve or sensitivity
analysis is allowed. Tested in `tests/test_system.py`, also with an advice file that was swapped on
purpose.

## Findings

### 1. The country is probably a leak. That is why it is off

The proposal had the country as a feature, grouped into PRT against the rest. It raises the AUC by
0.08 (boosting 0.695 → 0.777), and in the leak check it is the strongest column after the label
itself. That is too good to believe without checking. If the country is only filled in at check-in,
and stays on Portugal otherwise, it does not tell where the guest comes from but whether the guest
showed up. That is the label itself.

What the data says, for the bookings that are active on the decision date:

| | share PRT |
|---|---|
| checked out | 18 % |
| cancelled after the decision date | 52 % |
| no-show | 63 % |

- A no-show never arrived, and is still Portuguese in 63 % of the cases.
- Of the cancelled group bookings, 99 % is Portuguese, of those that checked out 26 %. Group bookings
  from outside Portugal cancel 0.2 % of the time.
- The same pattern holds for Offline TA/TO (89 % against 20 %) and Corporate (94 % against 52 %). For
  Online TA, where the guests book themselves, it is much weaker (29 % against 12 %).
- 14,176 of the 14,587 Non Refund bookings are Portuguese, and 99.4 % of those is cancelled. That fits
  the same mechanism.

This is not proof, because the booking system itself cannot be questioned. But all signals point the
same way, and a leak costs more than a feature you miss. That is why `use_country` is `false`. With
`true` you can still compare the model with country.

On the MAE per hotel night, the country helps little anyway: 4.58 against 4.72 on the validation, and
on the test it is even worse (5.39 against 5.11).

### 2. The check per group (PRT against the rest) is affected itself

Predicted/real number of cancellations per group:

| Model | PRT validation | rest validation | PRT test | rest test |
|---|---|---|---|---|
| rule of thumb | 0.53 | 1.31 | 0.45 | 1.86 |
| boosting without country | 0.37 | 1.13 | 0.32 | 1.58 |
| boosting with country | 0.85 | 0.76 | 0.71 | 1.25 |

Without country, every model strongly underestimates the Portuguese bookings and overestimates the
rest. If finding 1 is right, that is not a fairness problem of the model but of the grouping:
"Portuguese" then partly means "did not show up". A fair check per group needs a country that is known
at booking. That column does not exist in this export.

**Does the model still look at the country through a detour?** Segment and agent are related to the
country. Of the guests who checked out, 12 % of Online TA is Portuguese and 52 % of Corporate, and from
segment or agent alone you can guess PRT with an AUC of about 0.70 (notebook, section 9). Leaving out
the country therefore does not make the model blind to it. Still, the model does not follow the
country: on the validation it gives a Portuguese booking a probability of 12.2 % on average and the
rest 15.2 %, while 32.7 % of the Portuguese bookings cancel and 13.4 % of the rest. So the
underestimation of PRT does not come from a detour through segment or agent, but from the group itself.
It shows most clearly within one agent: for agent 28, 7 % of the guests who checked out is Portuguese,
and 100 % of those who cancelled. That also supports finding 1. For a fair check later, leaving out the
country is not enough: it also has to look at what segment and agent do per country.

### 3. The maximum hid what the model is worth. It was removed

In part 1 the hotel could never overbook more than 5 % of its capacity. With that maximum, all models
earned about the same: on the test 638 € per fully booked night for the rule of thumb, 633 € for
boosting. That was not because of the model. In City, the advice reached the maximum of 11 rooms on
98 % of the test nights, for every model. Then the maximum decides, not the model.

The same decision rule, with and without a maximum, and with and without the spread factor
(`results/audit/without_brake.csv`):

| € per full night | validation | test | too many (test) | guests moved per full night, test |
|---|---|---|---|---|
| rule of thumb, max 5 % | 352 | 638 | 5 % | 0.10 |
| boosting, max 5 % | 357 | 633 | 5 % | 0.09 |
| rule of thumb, no maximum | 328 | 540 | **31 %** | 1.76 |
| logreg, no maximum | 331 | 671 | 9 % | 0.32 |
| **boosting, no maximum** | **480** | **715** | 16 % | 0.54 |
| boosting, no maximum, no spread factor | 466 | 518 | **33 %** | 1.88 |

- **Without a maximum, boosting is clearly the best**, in euros too: +152 € per full night compared
  with the rule of thumb on the validation, +175 € on the test. The better prediction turns into money
  as soon as it is no longer cut off.
- **The rule of thumb needs a maximum.** It overestimates the number of cancellations and advises too
  many rooms on 31 % of the test nights, over the risk limit of 20 %. The maximum hid that error.
- **The spread factor does not hold back, it protects.** Without the factor, boosting drops from 715 to
  518 € on the test and goes over the risk limit. Within the validation too (tuning on January and
  February, measuring on March), it does not stay within the limit without the factor (36 %), and it
  does with the factor (19 %).

**That is why the maximum was removed** (`advice.max_share: null`) and the model was trained again. The
advice is now limited by the certainty of 0.80, not by a fixed number of rooms. The risk limit is the
criterion against which that certainty was chosen on the validation; it does not step in while
predicting. The price: on the test, 0.54 guests per full night are moved to another hotel instead of
0.09, in City 0.86. The euro proxy includes that (W = 2 × adr per guest). Over both hotels together it
stays within the risk limit (16 %), but City alone goes over it on the test (22 %). If the hotel still
wants a maximum, `max_share` in the config is enough; `results/audit/maximum.csv` shows what 5, 7.5 and
10 % cost.

### 4. The profit curve: 0.80 stays, also without a maximum

![Profit curve](../results/profit_curve.png)

| Model | peak validation | peak test |
|---|---|---|
| rule of thumb | 0.925 | 0.875 |
| logreg | 0.875 | 0.75 |
| boosting | 0.725 | 0.825 |

Without a maximum, the curve of boosting is no longer flat: below 0.70, the advice goes over the risk
limit on the validation (too many on more than 20 % of the nights) and the profit drops quickly. Above
0.85 it drops too. The certainty follows from the amounts (W / (r + W) = 0.80), and is only replaced if
another one stays within the risk limit on the validation and also demonstrably earns more. 0.725 earns
13.9 € more per full night, with a 90 % bootstrap interval of −34.9 to +56.6 €: not demonstrable. 0.80
stays (`results/audit/threshold.csv`). The point is not chosen on the test.

### 5. Calibration: roughly right, with noise

![Calibration](../results/calibration.png)

Each point is a tenth of the validation, about 440 bookings. Logreg and boosting roughly follow the
diagonal between 5 and 30 %, with outliers. Logreg is too confident at the top: in the highest tenth it
predicts 37 % and 20 % cancels. The rule of thumb has only a handful of different probabilities and
follows the diagonal worst. In total, boosting underestimates the number of cancellations per night by
10 % on the validation and overestimates it by 7 % on the test. That the error changes sign between
winter and summer points to the season rather than to the calibration. Per month that is clear: in City
−8.3 cancellations per night in January, +6.4 in June (`results/audit/segment_night.csv`). A shorter
training window (12 months), recalibrating per hotel and retraining every month were tested and
rejected (`experiments.csv`, `dispersion.csv`, `retraining.csv`). Retraining every month makes the bias
smaller, but the MAE on the validation demonstrably larger: 5.04 against 4.72 (interval of the
difference +0.09 to +0.59).

### 6. `adr` is the booked rate, also for a cancellation

According to the source, `adr` is the sum of the transactions of the stay divided by the number of
nights. For guests who checked out, it may therefore have been recalculated after the stay. If the
hotel set the price of a cancellation to 0 or filled it in differently, `adr` would give away the
outcome, as the country does. The check in the notebook (section 10):

- an adr of 0 or less is less common for cancellations (0.4 %) than for guests who checked out (2.3 %)
- per hotel the medians are less than 2 € apart, and per month both follow the season
- within the same hotel, month, segment and room type, the median is 1.00 for both
- cancellations more often have a round amount (48 against 42 %). With adr rounded to the euro, the AUC
  is 0.696 instead of 0.695 and the MAE 4.64 instead of 4.72: the model gains nothing from it

So `adr` stays a feature. Without adr the MAE is also 4.72: leaving it out is not demonstrably better
(with 200 iterations adr did help: 4.87 against 5.08).

## Limitations

What this project does not do, or simplifies:

- **The label is tied to the arrival** (contract A), not to each night. For the later nights of a long
  stay, the model decides with information from slightly earlier than necessary. Per night, the real
  number of cancellations differs by 1.0 to 1.6 on average from a contract per night
  ([docs/besliscontract.md](besliscontract.md)).
- **The euros are a proxy.** They are right if the night is exactly full on the decision date and every
  extra room is sold. "Fully booked" is measured afterwards, not on the decision date
  ([docs/business_assumptions.md](business_assumptions.md)).
- **The capacity is estimated.** The dataset does not say how many rooms there are. Rooms that were
  never sold do not show up.
- **The certainty of 0.80 is nominal.** Measured, fewer rooms than k come free on 11 % (validation) and
  16 % (test) of the nights, within the promise of 20 %.
- **No maximum per night.** Only the certainty limits the advice. Whether the hotel accepts 0.54 guests
  moved per full night is up to the revenue manager.
- **Features as they are in the export.** 20 % of the active bookings was changed at some point, and
  the export does not say when. Their value on the decision date may have been different
  ([docs/feature_beschikbaarheid.csv](feature_beschikbaarheid.csv)).
- **The validation is low season.** 30 fully booked nights are few to compare the euros on. That is why
  the choice is made on the MAE (164 hotel nights) and the threshold follows from the amounts.
- **Seasonal bias.** The error changes sign between winter and summer. With two years of data, this
  project cannot solve that; a shorter window, recalibration, retraining every month, weighting with
  recalibration and a certainty per hotel were tested and rejected. The risk per hotel and per month
  sometimes goes over the limit (Resort March 2017: 39 %); the monitoring watches that
  ([docs/justification.md](justification.md), section 13).
- **Segment and agent point to the country.** They stay features, because they are known at booking,
  but this way the model still partly sees the country. A fair check per country needs a country that
  is filled in at booking.
- **`adr` of guests who checked out may have been recalculated** after the stay. The model therefore
  learns from a price that can differ slightly from what the booking system showed on the decision
  date.
- **Shadow mode is a protocol, not a measurement.** The chain runs (API, batch job, monitoring, replay
  over the test period), but the state of the bookings on the decision date and the decision of the
  revenue manager have to come from a hotel ([docs/shadow_protocol.md](shadow_protocol.md)).
