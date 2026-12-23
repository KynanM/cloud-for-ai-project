"""Is the split fair? No future in the training, and the test stays untouched.

These tests do not check the limits with limits() itself, but with the arrival date and the horizon.
Otherwise you test the code with the code.
"""

import copy

import pandas as pd
import pytest

from src.data import arrival_date
from src.research.experiments import month_starts, retrain_limit
from src.train import limits, splits


@pytest.fixture(scope="module")
def parts(df, cfg):
    return splits(df, cfg)


def first_decision_date(start, cfg) -> pd.Timestamp:
    return pd.Timestamp(start) - pd.Timedelta(days=cfg["label"]["horizon_days"])


@pytest.mark.parametrize(
    ("train_part", "next_start"),
    [("training", "validation_start"), ("retraining", "test_start")],
)
def test_outcome_known_on_the_next_first_decision_date(parts, cfg, train_part, next_start):
    # You know a no-show the day after arrival. That has to be before the first decision date.
    last_outcome = arrival_date(parts[train_part]).max() + pd.Timedelta(days=1)
    assert last_outcome < first_decision_date(cfg["split"][next_start], cfg)


def test_embargo_is_at_least_the_horizon(parts, cfg):
    gap = arrival_date(parts["validation"]).min() - arrival_date(parts["training"]).max()
    assert gap.days > cfg["label"]["horizon_days"]


def test_test_set_overlaps_with_nothing(parts):
    test = set(parts["test"].index)
    for name in ["training", "validation", "retraining"]:
        assert not test & set(parts[name].index), name


def test_validation_does_not_overlap_with_training(parts):
    assert not set(parts["validation"].index) & set(parts["training"].index)


def test_retraining_contains_the_training(parts):
    assert set(parts["training"].index) <= set(parts["retraining"].index)


def test_test_set_is_exactly_the_period_in_the_config(parts, cfg):
    arrival = arrival_date(parts["test"])
    assert arrival.min() == pd.Timestamp(cfg["split"]["test_start"])
    assert arrival.max() == pd.Timestamp(cfg["split"]["test_end"])


def test_every_period_has_enough_bookings(parts):
    # With too few bookings in the validation, you choose the model on noise.
    for name, part in parts.items():
        assert len(part) >= 1000, name


def test_periods_in_the_wrong_order_are_refused(cfg):
    # Arrange: a test that starts before the validation
    error = copy.deepcopy(cfg)
    error["split"]["test_start"] = error["split"]["validation_start"]

    # Act and Assert
    with pytest.raises(ValueError, match="not consecutive"):
        limits(error)


def test_retraining_per_month_respects_the_embargo(cfg):
    # Arrange: every month of the validation and the test
    months = month_starts(cfg["split"]["validation_start"], cfg["split"]["test_end"])

    for month in months:
        # Act
        limit = retrain_limit(month, cfg)

        # Assert: the outcome of the last booking (a no-show: the day after arrival) is known
        # before the first decision date of the month, and no more than one day is lost
        decision_date = first_decision_date(month, cfg)
        assert limit + pd.Timedelta(days=1) < decision_date, month
        assert limit + pd.Timedelta(days=2) >= decision_date, month


def test_retraining_limit_is_that_of_the_fixed_split(cfg):
    # One rule for the embargo: the same limit as training and retraining
    g = limits(cfg)
    assert retrain_limit(g["validation_start"], cfg) == g["training_end"]
    assert retrain_limit(g["test_start"], cfg) == g["retraining_end"]
