# When is a label known?

A training label may only be used if the outcome was known at the moment the model is used. A date in
the past is not enough.

| Label | Known on | Consequence for the split |
|---|---|---|
| cancelled after T | the cancellation date, at the latest the arrival | known on the day of arrival |
| no-show | the day after the arrival | known on the day after arrival |
| checked out | at arrival you already know that it is not a cancellation or a no-show | known on the day after arrival |

The first decision date of the validation is 2 December 2016 (for the night of 1 January). At that
moment, the outcome is known of every booking with an arrival up to and including 30 November. That is
why the training stops on 2016-11-30 and the retraining on 2017-02-28 (embargo = horizon + 1 day,
`limits()` in `src/train.py`, checked in `tests/test_split.py`).

**Limitation.** Within the validation, the model is not updated: for the night of 31 March it decides
with the knowledge of 30 November, not with that of 1 March. That makes the validation stricter than
practice rather than more optimistic.

The features and their availability are in
[feature_beschikbaarheid.csv](feature_beschikbaarheid.csv). The column `known_on_T` says whether the
value exists on the decision date; `kan_later_change` says whether the export can show a later value.
20 % of the active bookings has at least one change (`booking_changes > 0`), and the export does not
say when it happened. For those bookings, the value in the export can differ from the one on T. This
export cannot repair that, so the report names it as a limitation.
