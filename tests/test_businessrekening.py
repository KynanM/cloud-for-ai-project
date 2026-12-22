"""De eurorekening en haar aannames, op getallen die je met de hand narekent.

`profit()` is een proxy: ze kent alleen k (extra verkocht) en het echte aantal annulaties. Ze
klopt als de nacht op het beslismoment precies volgeboekt is. `profit_physical()` rekent met de
kamers zelf, en toont waar de proxy afwijkt. Een rekensom is deterministisch: hier mag een exact
verwacht resultaat. Zie docs/business_assumptions.md.
"""

import numpy as np
import pytest

from src.nights import profit, profit_physical

ADR, R, W = 100.0, 0.5, 2.0


@pytest.mark.parametrize(
    ("k", "actual", "expected"),
    [
        (0, 10, 0.0),  # geen extra verkoop: niets gewonnen, niets verloren
        (5, 10, 250.0),  # minder extra verkocht dan er vrijkomen: 5 × 0,5 × 100
        (10, 10, 500.0),  # precies juist
        (12, 10, 100.0),  # 2 te veel: 10 × 50 − 2 × 200
        (3, 0, -600.0),  # niemand annuleert: 3 gasten doorverwijzen
    ],
)
def test_winst_met_de_hand(k, actual, expected):
    assert profit(k, actual, ADR, R, W) == pytest.approx(expected)


def test_lagere_opbrengst_en_hogere_kost():
    assert profit(5, 10, ADR, 0.3, W) == pytest.approx(150.0)
    assert profit(12, 10, ADR, R, 3.0) == pytest.approx(500.0 - 600.0)


def test_drempel_volgt_uit_r_en_w():
    # De k-de kamer loont zolang P(minstens k) × r ≥ (1 − P) × w, dus P ≥ w / (r + w)
    p = W / (R + W)
    assert p == pytest.approx(0.80)
    expected_profit = p * R * ADR - (1 - p) * W * ADR
    assert expected_profit == pytest.approx(0.0)


@pytest.mark.parametrize(("k", "actual"), [(0, 10), (5, 10), (10, 10), (12, 10), (3, 0)])
def test_proxy_is_exact_als_de_nacht_precies_vol_is(k, actual):
    assert profit_physical(k, actual, 100, 100, ADR, R, W) == pytest.approx(
        profit(k, actual, ADR, R, W)
    )


def test_proxy_mist_een_overboeking_die_er_al_was():
    # 110 boekingen voor 100 kamers, 10 annulaties, 5 extra verkocht: 105 gasten voor 100 kamers
    physical = profit_physical(5, 10, 110, 100, ADR, R, W)
    assert physical == pytest.approx(-5 * W * ADR)
    # De proxy denkt dat alle 5 een vrijgekomen kamer vonden
    assert profit(5, 10, ADR, R, W) == pytest.approx(5 * R * ADR)


def test_proxy_onderschat_bij_lege_kamers():
    # 90 boekingen voor 100 kamers: 10 kamers waren al vrij. 15 extra past, ook bij 10 annulaties
    assert profit_physical(15, 10, 90, 100, ADR, R, W) == pytest.approx(15 * R * ADR)
    assert profit(15, 10, ADR, R, W) == pytest.approx(10 * R * ADR - 5 * W * ADR)


def test_werkt_per_nacht_op_arrays():
    k, actual = np.array([0, 5, 12]), np.array([10, 10, 10])
    assert profit(k, actual, ADR, R, W).tolist() == pytest.approx([0.0, 250.0, 100.0])


@pytest.mark.parametrize(("k", "actual"), [(0, 10), (5, 10), (10, 10), (12, 10), (3, 0)])
def test_verkoopkans_1_is_de_proxy(k, actual):
    # Taak 4.1: met geboekt = capaciteit en elke extra kamer verkocht is profit_physical() de proxy
    assert profit_physical(k, actual, 100, 100, ADR, R, W, sale_probability=1.0) == pytest.approx(
        profit(k, actual, ADR, R, W)
    )


def test_niet_elke_extra_kamer_verkocht():
    # 10 geadviseerd, de helft verkocht: 5 kamers gevuld, niemand doorverwezen
    assert profit_physical(10, 10, 100, 100, ADR, R, W, sale_probability=0.5) == pytest.approx(
        250.0
    )
    # 12 geadviseerd, 0,5 → 6 verkocht, 10 vrij: geen doorverwijzing meer
    assert profit_physical(12, 10, 100, 100, ADR, R, W, sale_probability=0.5) == pytest.approx(
        300.0
    )
