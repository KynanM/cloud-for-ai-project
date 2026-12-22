"""Fase 3: blokbootstrap, rolling-origin-folds, de risiconoemers en de bescherming van de test."""

import numpy as np
import pandas as pd
import pytest

from src.folds import embargo_end, folds
from src.nights import assess
from src.research.robustness import block_bootstrap, wilson
from src.train import limits


def table_with(values, hotels=("City Hotel", "Resort Hotel")):
    dates = pd.date_range("2017-01-01", periods=len(values), freq="D")
    return pd.DataFrame(
        [
            {"hotel": h, "night": d, "difference": w}
            for d, w in zip(dates, values, strict=True)
            for h in hotels
        ]
    )


def test_blokbootstrap_bevat_het_gemiddelde():
    rng = np.random.default_rng(0)
    t = table_with(rng.normal(1.0, 1.0, 120))
    low, high = block_bootstrap(t, "difference", 7, seed=1)
    assert low < t["difference"].mean() < high


def test_afhankelijke_reeks_geeft_een_breder_interval_met_blokken():
    # Een trage reeks (hoge autocorrelatie): losse dagen onderschatten de onzekerheid
    rng = np.random.default_rng(3)
    series_ = np.cumsum(rng.normal(0, 1, 200)) / 5
    t = table_with(series_)
    narrow = np.subtract(*block_bootstrap(t, "difference", 1, seed=1)[::-1])
    wide = np.subtract(*block_bootstrap(t, "difference", 28, seed=1)[::-1])
    assert wide > narrow


def test_wilson():
    low, high = wilson(2, 10)
    assert 0 < low < 0.2 < high < 0.6
    assert np.isnan(wilson(0, 0)[0])


def test_embargo_is_dat_van_de_split(cfg):
    g = limits(cfg)
    assert embargo_end(g["validation_start"], cfg) == g["training_end"]
    assert embargo_end(g["test_start"], cfg) == g["retraining_end"]


def test_folds_respecteren_het_embargo_en_raken_de_test_niet(df, cfg):
    from src.data import arrival_date

    test_start = pd.Timestamp(cfg["split"]["test_start"])
    for fold in folds(df, cfg):
        assert arrival_date(fold.train).max() <= embargo_end(fold.begin, cfg)
        assert arrival_date(fold.measure).min() >= fold.begin
        assert arrival_date(fold.measure).max() <= fold.end < test_start


def test_risiconoemers_met_de_hand():
    # Vier nachten van één hotel; k en echt gekozen zodat elke noemer iets anders geeft
    nights = pd.DataFrame(
        {
            "hotel": ["City Hotel"] * 4,
            "night": pd.date_range("2017-01-01", periods=4),
            "expected": [5.0, 5.0, 0.2, 5.0],
            "variance": [1.0, 1.0, 0.1, 1.0],
            "actual": [2, 6, 0, 5],
            "adr": [100.0] * 4,
            "bookings": [50] * 4,
        }
    )
    occupied = pd.DataFrame(
        {"hotel": ["City Hotel"] * 4, "night": nights["night"], "occupied": [100, 100, 10, 10]}
    )
    cfg = {
        "advice": {"confidence": 0.8, "max_share": None, "fully_booked_from": 0.95},
        "amounts": {"r": 0.5, "w": 2.0, "sensitivity": []},
    }
    _, n = assess(nights, {"City Hotel": 1.0}, {"City Hotel": 100}, occupied, cfg, detail=True)
    t = assess(nights, {"City Hotel": 1.0}, {"City Hotel": 100}, occupied, cfg).set_index("hotel")
    row = t.loc["City Hotel"]
    too_many = n["actual"] < n["k"]
    assert row["too_many"] == pytest.approx(too_many.mean())
    assert row["too_many_full"] == pytest.approx(too_many[n["full"]].mean())
    assert row["too_many_k_pos"] == pytest.approx(too_many[n["k"] > 0].mean())
    assert row["nights_k_pos"] == (n["k"] > 0).sum()
    shortfall = np.maximum(n["k"] - n["actual"], 0)
    assert row["shortfall_mean"] == pytest.approx(shortfall.mean())
    assert row["shortfall_max"] == shortfall.max()


def test_de_test_is_afgeschermd(raw, cfg):
    from src.evaluate import with_variant
    from src.research.experiments import Setup

    o = Setup(raw, cfg)
    with pytest.raises(PermissionError, match="test"):
        o.run(with_variant(cfg, "rule_of_thumb", False), "test", "retraining", "test")
