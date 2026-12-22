"""De drie soorten uit `model.kind`, en het land aan of uit. Elk gekozen model moet dezelfde
beloftes houden: kansen, ruwe rijen aankunnen, opgeslagen en teruggeladen hetzelfde geven.
"""

import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import FunctionTransformer

from src.features import country_as_group
from src.predict import predict_probabilities
from src.train import build_pipeline, features_and_label, splits

# Elke test hier traint logreg en boosting, met en zonder land: buiten de snelle set
pytestmark = pytest.mark.slow

KINDS = ["rule_of_thumb", "logreg", "boosting"]


def with_variant(cfg, kind, country=True):
    new = copy.deepcopy(cfg)
    new["model"]["kind"] = kind
    new["features"]["use_country"] = country
    return new


@pytest.fixture(scope="module")
def parts(df, cfg):
    return splits(df, cfg)


@pytest.fixture(scope="module", params=KINDS)
def kind_and_model(request, parts, cfg):
    c = with_variant(cfg, request.param)
    return c, build_pipeline(c).fit(*features_and_label(parts["training"], c))


def test_kansen_tussen_0_en_1_zonder_nan(kind_and_model, parts):
    c, model = kind_and_model
    probabilities = predict_probabilities(model, parts["validation"], c)
    assert probabilities.shape == (len(parts["validation"]),)
    assert not np.isnan(probabilities).any()
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_neemt_ruwe_rijen(kind_and_model, parts):
    # Lege agent, children en country, een land dat nooit voorkwam, en een kolom te veel
    c, model = kind_and_model
    raw = parts["validation"].head(3).copy()
    raw["agent"] = np.nan
    raw["children"] = np.nan
    raw["country"] = [np.nan, "XXX", "PRT"]
    raw["something_unexpected"] = "negeer mij"
    assert predict_probabilities(model, raw, c).shape == (3,)


def test_persistence(kind_and_model, parts, tmp_path):
    c, model = kind_and_model
    joblib.dump(model, tmp_path / "model.joblib")
    reload = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(
        predict_probabilities(reload, parts["validation"], c),
        predict_probabilities(model, parts["validation"], c),
    )


def test_functies_in_de_pijplijn_staan_niet_in_train(kind_and_model):
    # `python -m src.train` draait als __main__: een functie uit train.py kan je na het
    # opslaan niet meer laden in src.predict. Zie src/features.py.
    c, model = kind_and_model
    functions = [
        step.func
        for step in _all_steps(model)
        if isinstance(step, FunctionTransformer) and step.func is not None
    ]
    if c["model"]["kind"] != "rule_of_thumb":
        assert {f.__name__ for f in functions} == {"to_text", "country_as_group"}
    assert all(f.__module__ == "src.features" for f in functions)


def _all_steps(object_):
    """Elke stap in een pijplijn, ook in geneste pijplijnen en ColumnTransformers."""
    yield object_
    children = getattr(object_, "steps", None) or getattr(object_, "transformers_", None) or []
    for kind in children:
        yield from _all_steps(kind[1])


def test_boosting_zelfde_seed_zelfde_model(parts, cfg):
    c = with_variant(cfg, "boosting")
    X, y = features_and_label(parts["training"], c)
    first = build_pipeline(c).fit(X, y)
    second = build_pipeline(c).fit(X, y)
    np.testing.assert_allclose(
        predict_probabilities(first, parts["validation"], c),
        predict_probabilities(second, parts["validation"], c),
    )


@pytest.mark.parametrize("kind", ["logreg", "boosting"])
def test_met_land_hangt_de_kans_af_van_het_land(kind, parts, cfg):
    # Arrange: dezelfde boekingen, één keer uit Portugal en één keer uit Spanje
    c = with_variant(cfg, kind, country=True)
    model = build_pipeline(c).fit(*features_and_label(parts["training"], c))
    portugal = parts["validation"].head(50).assign(country="PRT")
    spain = portugal.assign(country="ESP")

    # Act en Assert
    assert not np.allclose(
        predict_probabilities(model, portugal, c), predict_probabilities(model, spain, c)
    )


@pytest.mark.parametrize("kind", ["logreg", "boosting"])
def test_zonder_land_heeft_het_land_niet_nodig(kind, parts, cfg):
    c = with_variant(cfg, kind, country=False)
    model = build_pipeline(c).fit(*features_and_label(parts["training"], c))
    without_column = parts["validation"].head(5).drop(columns="country")
    assert predict_probabilities(model, without_column, c).shape == (5,)


def test_land_als_groep():
    countries = pd.DataFrame({"country": ["PRT", "ESP", np.nan, "XXX"]})
    assert country_as_group(countries)["country"].tolist() == ["PRT", "rest", "rest", "rest"]


def test_onbekende_soort_wordt_geweigerd(cfg):
    with pytest.raises(ValueError, match="Unknown model.kind"):
        build_pipeline(with_variant(cfg, "random_forest"))
