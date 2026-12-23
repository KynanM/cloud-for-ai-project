"""The three kinds from `model.kind`, and the country on or off. Every chosen model has to keep the
same promises: probabilities, accepting raw rows, and the same result after saving and loading.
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

# Every test here trains logreg and boosting, with and without country: outside the quick set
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


def test_probabilities_between_0_and_1_without_nan(kind_and_model, parts):
    c, model = kind_and_model
    probabilities = predict_probabilities(model, parts["validation"], c)
    assert probabilities.shape == (len(parts["validation"]),)
    assert not np.isnan(probabilities).any()
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_accepts_raw_rows(kind_and_model, parts):
    # Empty agent, children and country, a country that never occurred, and one column too many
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


def test_functions_in_the_pipeline_are_not_in_train(kind_and_model):
    # `python -m src.train` runs as __main__: a function from train.py cannot be loaded in
    # src.predict after saving. See src/features.py.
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
    """Every step in a pipeline, also in nested pipelines and ColumnTransformers."""
    yield object_
    children = getattr(object_, "steps", None) or getattr(object_, "transformers_", None) or []
    for kind in children:
        yield from _all_steps(kind[1])


def test_boosting_same_seed_same_model(parts, cfg):
    c = with_variant(cfg, "boosting")
    X, y = features_and_label(parts["training"], c)
    first = build_pipeline(c).fit(X, y)
    second = build_pipeline(c).fit(X, y)
    np.testing.assert_allclose(
        predict_probabilities(first, parts["validation"], c),
        predict_probabilities(second, parts["validation"], c),
    )


@pytest.mark.parametrize("kind", ["logreg", "boosting"])
def test_with_country_the_probability_depends_on_the_country(kind, parts, cfg):
    # Arrange: the same bookings, once from Portugal and once from Spain
    c = with_variant(cfg, kind, country=True)
    model = build_pipeline(c).fit(*features_and_label(parts["training"], c))
    portugal = parts["validation"].head(50).assign(country="PRT")
    spain = portugal.assign(country="ESP")

    # Act and Assert
    assert not np.allclose(
        predict_probabilities(model, portugal, c), predict_probabilities(model, spain, c)
    )


@pytest.mark.parametrize("kind", ["logreg", "boosting"])
def test_without_country_does_not_need_the_country(kind, parts, cfg):
    c = with_variant(cfg, kind, country=False)
    model = build_pipeline(c).fit(*features_and_label(parts["training"], c))
    without_column = parts["validation"].head(5).drop(columns="country")
    assert predict_probabilities(model, without_column, c).shape == (5,)


def test_country_as_group():
    countries = pd.DataFrame({"country": ["PRT", "ESP", np.nan, "XXX"]})
    assert country_as_group(countries)["country"].tolist() == ["PRT", "rest", "rest", "rest"]


def test_unknown_kind_is_refused(cfg):
    with pytest.raises(ValueError, match="Unknown model.kind"):
        build_pipeline(with_variant(cfg, "random_forest"))
