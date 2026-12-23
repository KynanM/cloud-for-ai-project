"""Test the data, not only the code. Garbage in, garbage out.

Every test below takes the real data, breaks something on purpose, and checks that the schema stops
it. A schema that lets everything through is not a schema.
"""

import pandas as pd
import pandera.errors
import pytest

from src import schema
from src.data import InvalidDataError, load_data, validate

LABEL_COLUMNS = ["reservation_status", "reservation_status_date"]


def test_real_data_is_valid(raw):
    schema.TRAINING.validate(raw)


def test_renamed_column_is_refused(raw):
    broken = raw.rename(columns={"adr": "adr_eur"})
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


def test_price_in_cents_is_refused(raw):
    # The quietest kind of error: the column still exists, the type is still right, the unit is
    # not.
    broken = raw.assign(adr=raw["adr"] * 100)
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


def test_lead_time_in_weeks_is_refused(raw):
    # Per row this does not show: every value stays between 0 and three years. The median does show
    # it.
    broken = raw.assign(lead_time=raw["lead_time"] // 7)
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


@pytest.mark.parametrize("status", ["Canceled", "Check-Out"])
def test_everybody_the_same_outcome_is_refused(raw, status):
    # Per row every status is valid. Only the share over the whole export gives it away.
    broken = raw.assign(reservation_status=status)
    with pytest.raises(pandera.errors.SchemaError, match="share of cancellations"):
        schema.TRAINING.validate(broken)


def test_too_few_cancellations_is_refused(raw):
    # An export from which most cancellations were filtered out: 10 % left
    cancellations = raw[raw["reservation_status"] != "Check-Out"]
    broken = pd.concat(
        [
            raw[raw["reservation_status"] == "Check-Out"],
            cancellations.sample(frac=0.15, random_state=0),
        ]
    )
    assert (broken["reservation_status"] != "Check-Out").mean() < 0.20
    with pytest.raises(pandera.errors.SchemaError, match="share of cancellations"):
        schema.TRAINING.validate(broken)


def test_load_data_says_which_check_fails(raw, tmp_path):
    # Arrange: a CSV in which everybody cancelled
    path = tmp_path / "only_cancellations.csv"
    raw.assign(reservation_status="Canceled").to_csv(path, index=False)

    # Act and Assert: not a wall of text, but the name of the check
    with pytest.raises(
        InvalidDataError, match="share of cancellations and no-shows is not between"
    ):
        load_data(path)


def test_predicting_does_not_check_the_share(raw):
    # When predicting there is no outcome, and a handful of bookings has no share
    schema.INPUT_DATA.validate(raw.head(5).drop(columns=LABEL_COLUMNS))


def test_unknown_hotel_is_refused(raw):
    broken = raw.copy()
    broken.loc[0, "hotel"] = "Airport Hotel"
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


@pytest.mark.parametrize("column", ["hotel", "lead_time", "adr", "deposit_type", "agent"])
def test_missing_column_is_refused(raw, column):
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(raw.drop(columns=[column]))


def test_predicting_does_not_ask_for_a_final_status(raw):
    # When predicting, you do not know the outcome yet. The input schema may not ask for it.
    schema.INPUT_DATA.validate(raw.drop(columns=LABEL_COLUMNS))


def test_cleaning_leaves_only_bookings_within_scope(df, cfg):
    lines = cfg["cleaning"]
    assert (df["deposit_type"] != lines["excluded_deposit"]).all()
    assert df["adr"].between(lines["adr_min"], lines["adr_max"], inclusive="neither").all()
    assert (df["stays_in_weekend_nights"] + df["stays_in_week_nights"] > 0).all()


def test_label_is_zero_or_one(df, cfg):
    assert set(df[cfg["target"]].unique()) == {0, 1}


def test_example_file_is_valid_input(cfg):
    load_data(cfg["data"]["example"], validate_with=schema.INPUT_DATA)


def test_several_errors_at_once_one_line_per_check(raw):
    # Arrange: three checks broken at once, one of them on two rows
    broken = raw.head(200).assign(reservation_status="Canceled")
    broken.loc[0:1, "hotel"] = "Airport Hotel"
    broken.loc[2, "adr"] = 50000.0

    # Act
    with pytest.raises(InvalidDataError) as error:
        validate(broken, schema.TRAINING, "broken.csv")

    # Assert: the text for the command line and the list for the API say the same
    assert str(error.value) == (
        "broken.csv does not match the schema:\n"
        "  adr: less_than(10000), 1 rows wrong, e.g. 50000.0\n"
        "  hotel: isin(['City Hotel', 'Resort Hotel']), 2 rows wrong, e.g. Airport Hotel\n"
        "  reservation_status: share of cancellations and no-shows is not between 20 and 50%,"
        " 1 rows wrong, e.g. False"
    )
    assert error.value.errors == [
        {"column": "adr", "check": "less_than(10000)", "rows": 1, "examples": ["50000.0"]},
        {
            "column": "hotel",
            "check": "isin(['City Hotel', 'Resort Hotel'])",
            "rows": 2,
            "examples": ["Airport Hotel"],
        },
        {
            "column": "reservation_status",
            "check": "share of cancellations and no-shows is not between 20 and 50%",
            "rows": 1,
            "examples": ["False"],
        },
    ]
