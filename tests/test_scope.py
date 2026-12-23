"""The scope: training and predicting share the same limit of what the model may judge.

Tested: the same predicates as clean(), every reason separately, contract A for the request as a
whole, and the policy exclude against reject.
"""

import copy

import pandas as pd
import pytest

from src.data import clean, load_data
from src.scope import (
    REASONS,
    OutOfScopeError,
    check_scope,
    within_cleaning,
)

NIGHT = pd.Timestamp("2017-08-15")
AS_OF = pd.Timestamp("2017-07-16")


@pytest.fixture(scope="module")
def example(cfg):
    return load_data(cfg["data"]["example"], validate_with=None)


def test_cleaning_and_scope_use_the_same_rules(raw, cfg):
    # On the full export: clean() keeps exactly the rows that are within the cleaning rules
    assert clean(raw, cfg).index.equals(raw[within_cleaning(raw, cfg)].index)


def test_the_example_is_completely_within_scope(example, cfg):
    within, excluded = check_scope(example, cfg, NIGHT, AS_OF)
    assert len(within) == len(example)
    assert excluded.empty


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("deposit_type", "Non Refund", "non_refund"),
        ("adr", -5.0, "adr_too_low"),
        ("adr", 0.0, "adr_too_low"),
        ("adr", 1500.0, "adr_too_high"),
        ("lead_time", 10, "lead_time_below_horizon"),
    ],
)
def test_every_reason_separately(example, cfg, column, value, reason):
    df = example.copy()
    df.loc[0, column] = value
    within, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert len(within) == len(df) - 1
    assert excluded.to_dict(orient="records") == [{"row": 0, "reason": reason}]


def test_zero_nights(example, cfg):
    df = example.copy()
    df.loc[0, ["stays_in_weekend_nights", "stays_in_week_nights"]] = 0
    _, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert excluded["reason"].tolist() == ["zero_nights"]


def test_a_booking_outside_the_night_does_not_count_but_is_not_excluded(example, cfg):
    # An export also holds bookings that arrive later. They are valid, just not for this night
    df = example.copy()
    df.loc[0, ["arrival_date_month", "arrival_date_day_of_month"]] = ["August", 30]
    within, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert len(within) == len(df)
    assert excluded.empty


def test_already_arrived_before_the_decision_date(example, cfg):
    df = example.copy()
    df.loc[0, ["arrival_date_month", "arrival_date_day_of_month"]] = ["July", 1]
    df.loc[0, ["stays_in_weekend_nights", "stays_in_week_nights"]] = [10, 40]
    _, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert excluded["reason"].tolist() == ["already_arrived"]


def test_as_of_must_follow_contract_a(example, cfg):
    with pytest.raises(OutOfScopeError) as error:
        check_scope(example, cfg, NIGHT, NIGHT - pd.Timedelta(days=10))
    assert error.value.reason == "as_of_not_contract_a"


def test_without_as_of_contract_a_is_assumed(example, cfg):
    within, _ = check_scope(example, cfg, NIGHT, None)
    assert len(within) == len(example)


def test_a_night_without_a_portfolio_is_refused(example, cfg):
    later = pd.Timestamp("2017-12-01")
    with pytest.raises(OutOfScopeError) as error:
        check_scope(example, cfg, later, later - pd.Timedelta(days=30))
    assert error.value.reason in {"no_portfolio", "everything_out_of_scope"}


def test_everything_out_of_scope_is_refused(example, cfg):
    df = example.copy()
    df["deposit_type"] = "Non Refund"
    with pytest.raises(OutOfScopeError) as error:
        check_scope(df, cfg, NIGHT, AS_OF)
    assert error.value.reason == "everything_out_of_scope"


def test_empty_is_refused(example, cfg):
    with pytest.raises(OutOfScopeError) as error:
        check_scope(example.head(0), cfg, NIGHT, AS_OF)
    assert error.value.reason == "empty"


def test_policy_reject(example, cfg):
    strict = copy.deepcopy(cfg)
    strict["inference"] = {"out_of_scope": "reject"}
    df = example.copy()
    df.loc[0, "adr"] = 1500.0
    with pytest.raises(OutOfScopeError) as error:
        check_scope(df, strict, NIGHT, AS_OF)
    assert error.value.reason == "out_of_scope"


def test_reasons_are_fixed():
    # The API and the documentation (docs/inputcontract.md) name these codes
    assert REASONS == [
        "non_refund",
        "adr_too_low",
        "adr_too_high",
        "zero_nights",
        "lead_time_below_horizon",
        "already_arrived",
    ]
