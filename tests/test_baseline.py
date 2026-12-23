"""The rule of thumb, on small home-made data, so that you can check the answer by hand."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

from src.baseline import RuleOfThumb, make_rule_of_thumb
from src.train import splits


def bookings(n, hotel="City Hotel", segment="Online TA", lead_time=45, arrival="2016-06-15"):
    """n bookings of the same kind, with the columns that the rule of thumb uses."""
    date = pd.Timestamp(arrival)
    return pd.DataFrame(
        {
            "hotel": [hotel] * n,
            "market_segment": [segment] * n,
            "lead_time": [lead_time] * n,
            "arrival_date_year": [date.year] * n,
            "arrival_date_month": [date.month_name()] * n,
            "arrival_date_day_of_month": [date.day] * n,
        }
    )


def together(*parts):
    """Join (bookings, number of cancellations) into X and y."""
    X = pd.concat([d for d, _ in parts], ignore_index=True)
    y = pd.Series(np.concatenate([[1] * a + [0] * (len(d) - a) for d, a in parts]))
    return X, y


def test_large_enough_gives_the_rate_of_the_group():
    # Arrange: 40 bookings, 10 cancel
    X, y = together((bookings(40), 10))

    # Act
    probability = RuleOfThumb().fit(X, y).predict_proba(bookings(1))[:, 1]

    # Assert
    assert probability == pytest.approx([0.25])


def test_too_small_a_group_falls_back_on_the_hotel():
    # Arrange: a large group (40, 4 cancel) and a small one (10, all 10 cancel)
    X, y = together((bookings(40), 4), (bookings(10, segment="Groups"), 10))

    # Act
    probability = (
        RuleOfThumb(minimum_group=30).fit(X, y).predict_proba(bookings(1, segment="Groups"))
    )

    # Assert: the rate of the hotel, 14 out of 50, not 100 %
    assert probability[0, 1] == pytest.approx(14 / 50)


def test_unknown_segment_gets_the_hotel():
    X, y = together((bookings(40), 4), (bookings(40, hotel="Resort Hotel"), 20))
    probability = RuleOfThumb().fit(X, y).predict_proba(bookings(1, segment="Aviation"))
    assert probability[0, 1] == pytest.approx(0.1)


def test_lead_time_classes_are_counted_separately():
    # 59 and 60 days are on either side of a limit
    X, y = together((bookings(40, lead_time=59), 4), (bookings(40, lead_time=60), 20))
    rule_of_thumb = RuleOfThumb().fit(X, y)
    probabilities = rule_of_thumb.predict_proba(
        pd.concat([bookings(1, lead_time=30), bookings(1, lead_time=119)])
    )
    assert probabilities[:, 1] == pytest.approx([0.1, 0.5])


def test_only_the_last_year_counts():
    # Arrange: two years ago everybody cancelled, last year nobody did
    X, y = together(
        (bookings(40, arrival="2015-08-01"), 40), (bookings(40, arrival="2016-11-30"), 0)
    )

    # Act
    with_window = RuleOfThumb(window_months=12).fit(X, y).predict_proba(bookings(1))[0, 1]
    everything = RuleOfThumb(window_months=None).fit(X, y).predict_proba(bookings(1))[0, 1]

    # Assert
    assert with_window == 0
    assert everything == pytest.approx(0.5)


def test_fit_first():
    with pytest.raises(NotFittedError):
        RuleOfThumb().predict_proba(bookings(1))


def test_can_be_cloned_like_a_model(cfg):
    # clone() uses get_params(): that is how the rule of thumb fits in the same evaluation as the
    # models
    copy = clone(make_rule_of_thumb(cfg))
    assert copy.get_params() == make_rule_of_thumb(cfg).get_params()


def test_on_real_data_probabilities_and_better_than_chance(df, cfg):
    parts = splits(df, cfg)
    training, validation = parts["training"], parts["validation"]
    rule_of_thumb = make_rule_of_thumb(cfg).fit(training, training[cfg["target"]])

    probabilities = rule_of_thumb.predict_proba(validation)

    assert probabilities.shape == (len(validation), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert roc_auc_score(validation[cfg["target"]], probabilities[:, 1]) > 0.5
