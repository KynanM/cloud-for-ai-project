"""From probabilities per booking to the advice per hotel night, on data you can check by hand."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import confidences_profit_curve
from src.nights import (
    advice,
    assess,
    capacity,
    coverage,
    dispersion_factor,
    occupancy,
    only_complete,
    per_night,
    profit,
)
from src.train import validate

TARGET = "cancels_after_decision_date"


def booking(arrival="2017-01-10", nights=1, hotel="City Hotel", label=0, adr=100.0):
    date = pd.Timestamp(arrival)
    return {
        "hotel": hotel,
        "arrival_date_year": date.year,
        "arrival_date_month": date.month_name(),
        "arrival_date_day_of_month": date.day,
        "stays_in_weekend_nights": 0,
        "stays_in_week_nights": nights,
        "adr": adr,
        TARGET: label,
        "reservation_status": "Canceled" if label else "Check-Out",
    }


def test_a_booking_counts_in_every_night_of_its_stay(cfg):
    # Arrange: three nights from 10 January, with probability 0.2, and the booking cancels
    part = pd.DataFrame([booking(nights=3, label=1)])

    # Act
    n = per_night(part, np.array([0.2]), cfg)

    # Assert
    assert n["night"].dt.day.tolist() == [10, 11, 12]
    assert n["expected"].tolist() == pytest.approx([0.2] * 3)
    assert n["variance"].tolist() == pytest.approx([0.16] * 3)
    assert n["actual"].tolist() == [1, 1, 1]


def test_bookings_on_the_same_night_are_added_up(cfg):
    part = pd.DataFrame([booking(label=1), booking(label=0), booking(hotel="Resort Hotel")])
    n = per_night(part, np.array([0.5, 0.25, 0.1]), cfg)
    city = n[n["hotel"] == "City Hotel"].iloc[0]
    assert (city["expected"], city["actual"], city["bookings"]) == (0.75, 1, 2)
    assert len(n) == 2


def test_only_nights_within_the_period(cfg):
    part = pd.DataFrame([booking(arrival="2017-03-30", nights=4)])
    n = per_night(part, np.array([0.1]), cfg, end="2017-03-31")
    assert len(n) == 2


def test_occupancy_counts_only_guests_who_checked_out():
    raw = pd.DataFrame([booking(nights=2), booking(nights=2), booking(label=1)])
    assert occupancy(raw)["occupied"].tolist() == [2, 2]


def test_capacity_is_a_percentile_up_to_the_date():
    occupied = pd.DataFrame(
        {
            "hotel": ["City Hotel"] * 3,
            "night": pd.to_datetime(["2016-01-01", "2016-01-02", "2017-01-01"]),
            "occupied": [100, 200, 999],
        }
    )
    assert capacity(occupied, "2016-12-31", 1.0) == {"City Hotel": 200}


def test_advice_as_calculated_by_hand():
    # µ = 10, σ = 2, z(0.80) = 0.8416: k <= 10 + 0.5 - 1.68 = 8.82
    assert advice([10], [4], 1.0, 0.80, 100).tolist() == [8]
    # A factor of 2 makes σ = 4: k <= 10.5 - 3.37 = 7.13
    assert advice([10], [4], 2.0, 0.80, 100).tolist() == [7]


def test_advice_never_below_zero_and_never_above_the_maximum():
    k = advice([0.0, 0.3, 50.0, 500.0], [0.0, 0.2, 10.0, 100.0], 1.0, 0.80, 11)
    assert k.min() >= 0
    assert k.max() <= 11
    assert k.tolist() == [0, 0, 11, 11]


def test_more_certainty_never_gives_more_rooms():
    expected, variance = np.linspace(0, 30, 50), np.linspace(0, 20, 50)
    lower = advice(expected, variance, 1.5, 0.70, 11)
    higher = advice(expected, variance, 1.5, 0.90, 11)
    assert np.all(higher <= lower)


def test_profit():
    # 3 overbooked, 5 cancel: 3 rooms sold. 3 overbooked, 1 cancels: 2 guests moved
    assert profit([3, 3], [5, 1], [100, 100], r=0.5, w=2.0).tolist() == [150, 50 - 400]


def test_spread_factor_is_at_least_1():
    good = pd.DataFrame(
        {"hotel": ["A"] * 2, "expected": [5, 5], "variance": [4, 4], "actual": [5, 5]}
    )
    wide = pd.DataFrame(
        {"hotel": ["B"] * 2, "expected": [5, 5], "variance": [1, 1], "actual": [2, 8]}
    )
    factor = dispersion_factor(pd.concat([good, wide]))
    assert factor == {"A": 1.0, "B": pytest.approx(3.0)}


def test_assess_gives_each_hotel_and_both(cfg):
    nights = pd.DataFrame(
        {
            "hotel": ["City Hotel", "Resort Hotel"],
            "night": pd.to_datetime(["2017-01-01"] * 2),
            "expected": [10.0, 2.0],
            "variance": [4.0, 1.0],
            "actual": [12, 1],
            "adr": [100.0, 80.0],
        }
    )
    occupied = nights[["hotel", "night"]].assign(occupied=[200, 50])
    cap = {"City Hotel": 200, "Resort Hotel": 180}
    factor = {"City Hotel": 1.0, "Resort Hotel": 1.0}

    table = assess(nights, factor, cap, occupied, cfg).set_index("hotel")

    assert list(table.index) == ["City Hotel", "Resort Hotel", "both"]
    assert table.loc["both", "mae"] == pytest.approx(1.5)
    # Only City is fully booked: k = 8, 12 cancel, 8 × 0.5 × 100 = 400
    assert table.loc["City Hotel", "euro_per_full_night"] == pytest.approx(400)
    assert table.loc["both", "full_nights"] == 1


def test_the_model_beats_the_rule_of_thumb_on_the_validation(df, cfg):
    # The same gate as in src.train: otherwise the model has no reason to exist
    v = validate(df, cfg)
    assert v["mae"] < v["mae_rule_of_thumb"]


def test_the_certainties_of_the_profit_curve_come_from_the_config(cfg):
    z = confidences_profit_curve(cfg)
    w = cfg["advice"]["profit_curve"]
    # Start and end included, even though the step is not a neat binary number
    assert z[0] == w["from"] and z[-1] == w["to"]
    assert len(z) == round((w["to"] - w["from"]) / w["step"]) + 1
    assert cfg["advice"]["confidence"] in z


def test_coverage_measures_who_still_stays_from_before_the_period(cfg):
    # Arrange: one guest arrives on 30 December for 5 nights, one on 1 January for 1 night
    all_bookings = pd.DataFrame(
        [booking(arrival="2016-12-30", nights=5), booking(arrival="2017-01-01", nights=1)]
    )

    # Act
    cover = coverage(all_bookings, "2017-01-01", "2017-01-10").set_index("night")["coverage"]

    # Assert: on 1 January half is in the period, after that nobody from inside is left
    assert cover[pd.Timestamp("2017-01-01")] == pytest.approx(0.5)
    assert cover[pd.Timestamp("2017-01-02")] == pytest.approx(0.0)
    assert pd.Timestamp("2017-01-05") not in cover.index


def test_incomplete_nights_are_dropped(cfg):
    all_bookings = pd.DataFrame(
        [booking(arrival="2016-12-30", nights=3), booking(arrival="2017-01-01", nights=4)]
    )
    part = all_bookings.iloc[[1]]
    n = per_night(part, np.array([0.1]), cfg, "2017-01-01", "2017-01-31")
    complete = only_complete(n, coverage(all_bookings, "2017-01-01", "2017-01-31"), 0.95)
    # 1 January shares the guest of 30 December (their last night): dropped. Complete from 2
    # January
    assert complete["night"].dt.day.tolist() == [2, 3, 4]


def test_assess_reports_bias_zero_and_maximum_advice(cfg):
    # Arrange: one night where k reaches the maximum, one with k = 0
    nights = pd.DataFrame(
        {
            "hotel": ["City Hotel", "City Hotel"],
            "night": pd.to_datetime(["2017-01-01", "2017-01-02"]),
            "expected": [30.0, 0.2],
            "variance": [4.0, 0.16],
            "actual": [27, 1],
            "adr": [100.0, 100.0],
        }
    )
    occupied = nights[["hotel", "night"]].assign(occupied=[0, 0])

    # Act
    cfg_5 = {**cfg, "advice": {**cfg["advice"], "max_share": 0.05}}
    table = assess(nights, {"City Hotel": 1.0}, {"City Hotel": 200}, occupied, cfg_5)
    both = table.set_index("hotel").loc["both"]

    # Assert: bias = mean of (+3, -0.8); maximum = 5 % of 200 = 10
    assert both["bias"] == pytest.approx(1.1)
    assert both["zero_advice"] == pytest.approx(0.5)
    assert both["max_advice"] == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(20))
def test_one_night_without_rolling_out_is_the_same(seed, df, cfg):
    # E9: the route for one night must give exactly what the general route (roll_out) gives
    from src.data import arrival_date
    from src.nights import _all_nights, _one_night

    rng = np.random.default_rng(seed)
    part = df.iloc[rng.choice(len(df), size=500, replace=False)]
    probabilities = rng.random(len(part))
    night = arrival_date(part).iloc[rng.integers(len(part))] + pd.Timedelta(
        days=int(rng.integers(0, 3))
    )
    if seed % 2:
        part = part.drop(columns=cfg["target"])  # as when predicting: without a label

    expected = _all_nights(part, probabilities, cfg, begin=night, end=night)
    received = _one_night(part, probabilities, cfg, night)

    pd.testing.assert_frame_equal(received, expected)
    # per_night() itself chooses the fast route for one night, with the same output
    pd.testing.assert_frame_equal(per_night(part, probabilities, cfg, night, night), expected)
