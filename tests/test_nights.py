"""Van kansen per boeking naar het advies per hotel-nacht, op data die je met de hand narekent."""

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


def test_een_boeking_telt_in_elke_nacht_van_haar_verblijf(cfg):
    # Arrange: drie nachten vanaf 10 januari, met kans 0,2, en ze annuleert
    part = pd.DataFrame([booking(nights=3, label=1)])

    # Act
    n = per_night(part, np.array([0.2]), cfg)

    # Assert
    assert n["night"].dt.day.tolist() == [10, 11, 12]
    assert n["expected"].tolist() == pytest.approx([0.2] * 3)
    assert n["variance"].tolist() == pytest.approx([0.16] * 3)
    assert n["actual"].tolist() == [1, 1, 1]


def test_boekingen_op_dezelfde_nacht_worden_opgeteld(cfg):
    part = pd.DataFrame([booking(label=1), booking(label=0), booking(hotel="Resort Hotel")])
    n = per_night(part, np.array([0.5, 0.25, 0.1]), cfg)
    city = n[n["hotel"] == "City Hotel"].iloc[0]
    assert (city["expected"], city["actual"], city["bookings"]) == (0.75, 1, 2)
    assert len(n) == 2


def test_alleen_nachten_binnen_de_periode(cfg):
    part = pd.DataFrame([booking(arrival="2017-03-30", nights=4)])
    n = per_night(part, np.array([0.1]), cfg, end="2017-03-31")
    assert len(n) == 2


def test_bezetting_telt_alleen_wie_uitcheckte():
    raw = pd.DataFrame([booking(nights=2), booking(nights=2), booking(label=1)])
    assert occupancy(raw)["occupied"].tolist() == [2, 2]


def test_capaciteit_is_een_percentiel_tot_de_datum():
    occupied = pd.DataFrame(
        {
            "hotel": ["City Hotel"] * 3,
            "night": pd.to_datetime(["2016-01-01", "2016-01-02", "2017-01-01"]),
            "occupied": [100, 200, 999],
        }
    )
    assert capacity(occupied, "2016-12-31", 1.0) == {"City Hotel": 200}


def test_advies_zoals_met_de_hand_uitgerekend():
    # µ = 10, σ = 2, z(0,80) = 0,8416: k <= 10 + 0,5 - 1,68 = 8,82
    assert advice([10], [4], 1.0, 0.80, 100).tolist() == [8]
    # Een factor 2 maakt σ = 4: k <= 10,5 - 3,37 = 7,13
    assert advice([10], [4], 2.0, 0.80, 100).tolist() == [7]


def test_advies_nooit_onder_nul_en_nooit_boven_het_maximum():
    k = advice([0.0, 0.3, 50.0, 500.0], [0.0, 0.2, 10.0, 100.0], 1.0, 0.80, 11)
    assert k.min() >= 0
    assert k.max() <= 11
    assert k.tolist() == [0, 0, 11, 11]


def test_meer_zekerheid_geeft_nooit_meer_kamers():
    expected, variance = np.linspace(0, 30, 50), np.linspace(0, 20, 50)
    lower = advice(expected, variance, 1.5, 0.70, 11)
    higher = advice(expected, variance, 1.5, 0.90, 11)
    assert np.all(higher <= lower)


def test_profit():
    # 3 overboekt, 5 annuleren: 3 kamers verkocht. 3 overboekt, 1 annuleert: 2 doorverwezen
    assert profit([3, 3], [5, 1], [100, 100], r=0.5, w=2.0).tolist() == [150, 50 - 400]


def test_spreidingsfactor_is_minstens_1():
    good = pd.DataFrame(
        {"hotel": ["A"] * 2, "expected": [5, 5], "variance": [4, 4], "actual": [5, 5]}
    )
    wide = pd.DataFrame(
        {"hotel": ["B"] * 2, "expected": [5, 5], "variance": [1, 1], "actual": [2, 8]}
    )
    factor = dispersion_factor(pd.concat([good, wide]))
    assert factor == {"A": 1.0, "B": pytest.approx(3.0)}


def test_beoordeel_geeft_elk_hotel_en_beide(cfg):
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
    # Alleen City is volgeboekt: k = 8, 12 annuleren, 8 × 0,5 × 100 = 400
    assert table.loc["City Hotel", "euro_per_full_night"] == pytest.approx(400)
    assert table.loc["both", "full_nights"] == 1


def test_het_model_verslaat_de_vuistregel_op_de_validatie(df, cfg):
    # Dezelfde poort als in src.train: anders heeft het model geen reden om te bestaan
    v = validate(df, cfg)
    assert v["mae"] < v["mae_rule_of_thumb"]


def test_de_zekerheden_van_de_winstcurve_komen_uit_de_config(cfg):
    z = confidences_profit_curve(cfg)
    w = cfg["advice"]["profit_curve"]
    # Begin en einde inbegrepen, ook al is de stap geen mooi binair getal
    assert z[0] == w["from"] and z[-1] == w["to"]
    assert len(z) == round((w["to"] - w["from"]) / w["step"]) + 1
    assert cfg["advice"]["confidence"] in z


def test_dekking_meet_wie_van_voor_de_periode_nog_blijft(cfg):
    # Arrange: één gast komt op 30 december voor 5 nachten, één op 1 januari voor 1 nacht
    all_bookings = pd.DataFrame(
        [booking(arrival="2016-12-30", nights=5), booking(arrival="2017-01-01", nights=1)]
    )

    # Act
    cover = coverage(all_bookings, "2017-01-01", "2017-01-10").set_index("night")["coverage"]

    # Assert: op 1 januari zit de helft in de periode, daarna niemand meer van binnen
    assert cover[pd.Timestamp("2017-01-01")] == pytest.approx(0.5)
    assert cover[pd.Timestamp("2017-01-02")] == pytest.approx(0.0)
    assert pd.Timestamp("2017-01-05") not in cover.index


def test_onvolledige_nachten_vallen_weg(cfg):
    all_bookings = pd.DataFrame(
        [booking(arrival="2016-12-30", nights=3), booking(arrival="2017-01-01", nights=4)]
    )
    part = all_bookings.iloc[[1]]
    n = per_night(part, np.array([0.1]), cfg, "2017-01-01", "2017-01-31")
    complete = only_complete(n, coverage(all_bookings, "2017-01-01", "2017-01-31"), 0.95)
    # 1 januari deelt de gast van 30 december (zijn laatste nacht): weg. Vanaf 2 januari volledig
    assert complete["night"].dt.day.tolist() == [2, 3, 4]


def test_beoordeel_meldt_bias_nul_en_maximum_adviezen(cfg):
    # Arrange: één nacht waar k het maximum raakt, één met k = 0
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

    # Assert: bias = gemiddelde van (+3, -0,8); maximum = 5 % van 200 = 10
    assert both["bias"] == pytest.approx(1.1)
    assert both["zero_advice"] == pytest.approx(0.5)
    assert both["max_advice"] == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(20))
def test_een_nacht_zonder_uitrollen_is_hetzelfde(seed, df, cfg):
    # Taak 1.6 (E9): de route voor één nacht moet exact de algemene route (roll_out) geven
    from src.data import arrival_date
    from src.nights import _all_nights, _one_night

    rng = np.random.default_rng(seed)
    part = df.iloc[rng.choice(len(df), size=500, replace=False)]
    probabilities = rng.random(len(part))
    night = arrival_date(part).iloc[rng.integers(len(part))] + pd.Timedelta(
        days=int(rng.integers(0, 3))
    )
    if seed % 2:
        part = part.drop(columns=cfg["target"])  # zoals bij voorspellen: zonder label

    expected = _all_nights(part, probabilities, cfg, begin=night, end=night)
    received = _one_night(part, probabilities, cfg, night)

    pd.testing.assert_frame_equal(received, expected)
    # per_night() kiest voor één nacht zelf de snelle route, met dezelfde uitvoer
    pd.testing.assert_frame_equal(per_night(part, probabilities, cfg, night, night), expected)
