"""Is de split eerlijk? Geen toekomst in de training, en de test blijft onaangeroerd.

Deze tests rekenen de grenzen niet na met limits() zelf, maar met de aankomstdatum en de
horizon. Anders test je de code met de code.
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
def test_afloop_gekend_op_het_eerste_beslismoment_erna(parts, cfg, train_part, next_start):
    # Een no-show ken je de dag na aankomst. Dat moet vóór het eerste beslismoment liggen.
    last_outcome = arrival_date(parts[train_part]).max() + pd.Timedelta(days=1)
    assert last_outcome < first_decision_date(cfg["split"][next_start], cfg)


def test_embargo_is_minstens_de_horizon(parts, cfg):
    gat = arrival_date(parts["validation"]).min() - arrival_date(parts["training"]).max()
    assert gat.days > cfg["label"]["horizon_days"]


def test_test_overlapt_met_niets(parts):
    test = set(parts["test"].index)
    for name in ["training", "validation", "retraining"]:
        assert not test & set(parts[name].index), name


def test_validatie_overlapt_niet_met_training(parts):
    assert not set(parts["validation"].index) & set(parts["training"].index)


def test_hertraining_bevat_de_training(parts):
    assert set(parts["training"].index) <= set(parts["retraining"].index)


def test_test_is_precies_de_periode_uit_de_config(parts, cfg):
    arrival = arrival_date(parts["test"])
    assert arrival.min() == pd.Timestamp(cfg["split"]["test_start"])
    assert arrival.max() == pd.Timestamp(cfg["split"]["test_end"])


def test_elke_periode_heeft_genoeg_boekingen(parts):
    # Te weinig boekingen in de validatie, en je kiest het model op ruis.
    for name, part in parts.items():
        assert len(part) >= 1000, name


def test_periodes_in_de_verkeerde_volgorde_worden_geweigerd(cfg):
    # Arrange: een test die vóór de validatie begint
    error = copy.deepcopy(cfg)
    error["split"]["test_start"] = error["split"]["validation_start"]

    # Act en Assert
    with pytest.raises(ValueError, match="not consecutive"):
        limits(error)


def test_hertrainen_per_maand_respecteert_het_embargo(cfg):
    # Arrange: elke maand van de validatie en de test
    months = month_starts(cfg["split"]["validation_start"], cfg["split"]["test_end"])

    for month in months:
        # Act
        limit = retrain_limit(month, cfg)

        # Assert: de afloop van de laatste boeking (een no-show: de dag na aankomst) is gekend
        # vóór het eerste beslismoment van de maand, en er gaat niet meer dan één dag verloren
        decision_date = first_decision_date(month, cfg)
        assert limit + pd.Timedelta(days=1) < decision_date, month
        assert limit + pd.Timedelta(days=2) >= decision_date, month


def test_hertraingrens_is_die_van_de_vaste_split(cfg):
    # Eén regel voor het embargo: dezelfde grens als training en hertraining
    g = limits(cfg)
    assert retrain_limit(g["validation_start"], cfg) == g["training_end"]
    assert retrain_limit(g["test_start"], cfg) == g["retraining_end"]
