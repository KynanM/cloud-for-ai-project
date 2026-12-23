"""The decision contract and the loss calculation, on bookings you can check by hand.

Contract A (what the model does): decision date T = arrival − 30 days, for every night.
Contract B: T = that night − 30 days. See src/research/audit.py and docs/besliscontract.md.
"""

import numpy as np
import pandas as pd
import pytest

from src.research.audit import booking_nights, contract
from src.research.experiments import bootstrap, losses


def booking(arrival, nights, lead_time, status="Check-Out", status_date=None):
    date = pd.Timestamp(arrival)
    return {
        "hotel": "City Hotel",
        "arrival_date_year": date.year,
        "arrival_date_month": date.month_name(),
        "arrival_date_day_of_month": date.day,
        "stays_in_weekend_nights": 0,
        "stays_in_week_nights": nights,
        "lead_time": lead_time,
        "reservation_status": status,
        "reservation_status_date": status_date or f"{date:%Y-%m-%d}",
    }


def test_cancellation_between_both_decision_dates_counts_only_in_a(cfg):
    # Arrival 1 March, 40 nights. T(arrival) = 30 January. Cancelled on 15 February. For the night
    # of 1 April, T(night) = 2 March: by then it was already cancelled.
    clean_df = pd.DataFrame(
        [booking("2017-03-01", 40, 100, status="Canceled", status_date="2017-02-15")]
    )
    bn = booking_nights(clean_df, cfg).set_index("night")

    assert bn["in_a"].all()
    assert bool(bn.loc[pd.Timestamp("2017-03-01"), "in_b"])  # T = 30 January: still active
    assert not bool(bn.loc[pd.Timestamp("2017-04-01"), "in_b"])


def test_late_booking_with_a_long_stay_counts_only_in_b(cfg):
    # Booked 10 days ahead, 40 nights: not active 30 days before arrival, but active 30 days before
    # the nights from day 20
    clean_df = pd.DataFrame([booking("2017-03-01", 40, 10)])
    bn = booking_nights(clean_df, cfg)

    assert not bn["in_a"].any()
    assert bn["in_b"].sum() == 40 - 20


def test_contract_counts_the_differences(cfg):
    clean_df = pd.DataFrame(
        [
            booking("2017-03-01", 40, 100, status="Canceled", status_date="2017-02-15"),
            booking("2017-03-01", 40, 10),
        ]
    )
    c = contract(booking_nights(clean_df, cfg)).set_index("selection")["booking_nights"]
    assert c["A boekingsgebonden"] == 40
    assert c["alleen B: geboekt na T(aankomst), vóór T(nacht)"] == 20


def test_losses_add_up_to_perfect(cfg):
    # Three full nights: the maximum is reached, too careful, and too many advised
    n = pd.DataFrame(
        {
            "full": [True, True, True],
            "adr": [100.0, 100.0, 100.0],
            "actual": [20, 8, 3],
            "maximum": [11, 11, 11],
            "k": [11, 5, 6],
        }
    )
    r, w = cfg["amounts"]["r"], cfg["amounts"]["w"]
    n["euro"] = 100.0 * (
        r * np.minimum(n["k"], n["actual"]) - w * np.maximum(n["k"] - n["actual"], 0)
    )

    v = losses(n, cfg)

    totals = v["euro"] + v["through_maximum"] + v["through_caution"] + v["through_walked"]
    assert totals.tolist() == pytest.approx(v["perfect"].tolist())
    assert v["through_maximum"].tolist() == pytest.approx([450.0, 0.0, 0.0])
    assert v["through_caution"].tolist() == pytest.approx([0.0, 150.0, 0.0])
    assert v["through_walked"].tolist() == pytest.approx([0.0, 0.0, 600.0])


def test_bootstrap_is_reproducible_and_contains_the_mean():
    difference = pd.Series([1.0, -2.0, 3.0, 0.5, 4.0, -1.0])
    a, b = bootstrap(difference, seed=42), bootstrap(difference, seed=42)
    assert a == b
    assert a[0] < difference.mean() < a[1]
