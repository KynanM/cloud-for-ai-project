"""The revenue manager's rule of thumb: the baseline every model has to beat.

A revenue manager does not look at 20 columns. They look at how many bookings of the same kind
cancelled in the past: per hotel, market segment and how far ahead the booking was made.
That percentage is the probability for every new booking of that kind.

Two choices make it a fair baseline and not a straw man:

- all history by default. At first only the last 12 months were used, because cancellation
  behaviour shifts; on the validation set all history turned out better (MAE 6.36 against 6.65,
  `results/audit/experiments.csv`). A window can still be set with `window_months`
- a group with too few bookings gets the percentage of the hotel. Three bookings of which one
  cancels is not 33%

The class has `fit` and `predict_proba` like a scikit-learn model, so it fits in the same
evaluation. It takes raw rows and picks the columns it needs itself.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .data import arrival_date


class RuleOfThumb(ClassifierMixin, BaseEstimator):
    """The historical cancellation rate per hotel × market_segment × lead_time class.

    window_months    only bookings that arrive within this many months before the last arrival
                     in the training data. None: all history
    lead_time_edges  the limits between the classes, in days. (60, 120, 240) gives
                     <60, 60–120, 120–240 and 240+. Active bookings have at least 30
    minimum_group    a group with fewer bookings falls back on the hotel
    """

    def __init__(self, window_months=None, lead_time_edges=(60, 120, 240), minimum_group=30):
        self.window_months = window_months
        self.lead_time_edges = lead_time_edges
        self.minimum_group = minimum_group

    def _group(self, X: pd.DataFrame) -> pd.Series:
        limits = [-np.inf, *self.lead_time_edges, np.inf]
        bucket = pd.cut(X["lead_time"], limits, right=False, labels=False)
        return (
            X["hotel"].astype(str)
            + " | "
            + X["market_segment"].astype(str)
            + " | "
            + bucket.astype(str)
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RuleOfThumb":
        """Count the cancellation rate per group (with enough bookings) and per hotel."""
        y = pd.Series(np.asarray(y), index=X.index)
        if self.window_months is not None:
            arrival = arrival_date(X)
            begin = arrival.max() - pd.DateOffset(months=self.window_months)
            X, y = X[arrival > begin], y[arrival > begin]

        per_group = y.groupby(self._group(X)).agg(["mean", "size"])
        large_enough = per_group["size"] >= self.minimum_group
        self.per_group_ = per_group.loc[large_enough, "mean"]
        self.per_hotel_ = y.groupby(X["hotel"]).mean()
        self.general_ = y.mean()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Per booking [P(no), P(yes)]. Unknown group: use the hotel. Unknown hotel: use all."""
        check_is_fitted(self)
        probability = (
            self._group(X)
            .map(self.per_group_)
            .fillna(X["hotel"].map(self.per_hotel_))
            .fillna(self.general_)
            .to_numpy(dtype=float)
        )
        return np.column_stack([1 - probability, probability])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Yes/no per booking (probability ≥ 0.5), for scikit-learn; the advice does not use it."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_rule_of_thumb(cfg: dict) -> RuleOfThumb:
    """The rule of thumb with the settings from `rule_of_thumb` in the config."""
    settings = cfg["rule_of_thumb"]
    return RuleOfThumb(
        window_months=settings["window_months"],
        lead_time_edges=tuple(settings["lead_time_edges"]),
        minimum_group=settings["minimum_group"],
    )
