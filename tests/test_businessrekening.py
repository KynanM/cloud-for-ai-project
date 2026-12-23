"""The euro calculation and its assumptions, on numbers you can check by hand.

`profit()` is a proxy: it only knows k (sold extra) and the real number of cancellations. It is
right if the night is exactly full on the decision date. `profit_physical()` calculates with the
rooms themselves, and shows where the proxy is off. A calculation is deterministic, so an exact
expected result is fine here. See docs/business_assumptions.md.
"""

import numpy as np
import pytest

from src.nights import profit, profit_physical

ADR, R, W = 100.0, 0.5, 2.0


@pytest.mark.parametrize(
    ("k", "actual", "expected"),
    [
        (0, 10, 0.0),  # nothing sold extra: nothing gained, nothing lost
        (5, 10, 250.0),  # fewer sold extra than come free: 5 × 0.5 × 100
        (10, 10, 500.0),  # exactly right
        (12, 10, 100.0),  # 2 too many: 10 × 50 − 2 × 200
        (3, 0, -600.0),  # nobody cancels: 3 guests to move
    ],
)
def test_profit_by_hand(k, actual, expected):
    assert profit(k, actual, ADR, R, W) == pytest.approx(expected)


def test_lower_revenue_and_higher_cost():
    assert profit(5, 10, ADR, 0.3, W) == pytest.approx(150.0)
    assert profit(12, 10, ADR, R, 3.0) == pytest.approx(500.0 - 600.0)


def test_threshold_follows_from_r_and_w():
    # The k-th room pays off as long as P(at least k) × r ≥ (1 − P) × w, so P ≥ w / (r + w)
    p = W / (R + W)
    assert p == pytest.approx(0.80)
    expected_profit = p * R * ADR - (1 - p) * W * ADR
    assert expected_profit == pytest.approx(0.0)


@pytest.mark.parametrize(("k", "actual"), [(0, 10), (5, 10), (10, 10), (12, 10), (3, 0)])
def test_proxy_is_exact_if_the_night_is_exactly_full(k, actual):
    assert profit_physical(k, actual, 100, 100, ADR, R, W) == pytest.approx(
        profit(k, actual, ADR, R, W)
    )


def test_proxy_misses_an_overbooking_that_was_already_there():
    # 110 bookings for 100 rooms, 10 cancellations, 5 sold extra: 105 guests for 100 rooms
    physical = profit_physical(5, 10, 110, 100, ADR, R, W)
    assert physical == pytest.approx(-5 * W * ADR)
    # The proxy thinks all 5 found a room that came free
    assert profit(5, 10, ADR, R, W) == pytest.approx(5 * R * ADR)


def test_proxy_underestimates_with_empty_rooms():
    # 90 bookings for 100 rooms: 10 rooms were already free. 15 extra fits, also with 10
    # cancellations
    assert profit_physical(15, 10, 90, 100, ADR, R, W) == pytest.approx(15 * R * ADR)
    assert profit(15, 10, ADR, R, W) == pytest.approx(10 * R * ADR - 5 * W * ADR)


def test_works_per_night_on_arrays():
    k, actual = np.array([0, 5, 12]), np.array([10, 10, 10])
    assert profit(k, actual, ADR, R, W).tolist() == pytest.approx([0.0, 250.0, 100.0])


@pytest.mark.parametrize(("k", "actual"), [(0, 10), (5, 10), (10, 10), (12, 10), (3, 0)])
def test_sale_probability_1_is_the_proxy(k, actual):
    # With booked = capacity and every extra room sold, profit_physical() is the proxy
    assert profit_physical(k, actual, 100, 100, ADR, R, W, sale_probability=1.0) == pytest.approx(
        profit(k, actual, ADR, R, W)
    )


def test_not_every_extra_room_sold():
    # 10 advised, half of them sold: 5 rooms filled, nobody moved
    assert profit_physical(10, 10, 100, 100, ADR, R, W, sale_probability=0.5) == pytest.approx(
        250.0
    )
    # 12 advised, 0.5 → 6 sold, 10 free: nobody has to move any more
    assert profit_physical(12, 10, 100, 100, ADR, R, W, sale_probability=0.5) == pytest.approx(
        300.0
    )
