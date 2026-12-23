"""Test a model without knowing what exactly it should predict.

`assert result == expected` does not work here: there is no expected value. What you can fix:

1. form and type of the output
2. invariants: things that must always be true
3. the pipeline: raw input in, prediction out, without breaking
4. persistence: saved and loaded again gives the same
5. reproducibility: same seed, same model
6. a lower limit: worse than this may not go to production
"""

import joblib
import numpy as np
import pytest

from src.data import load_data
from src.predict import load_model, predict_probabilities
from src.schema import INPUT_DATA
from src.train import train


def test_form_one_probability_per_booking(model, df, cfg):
    probabilities = predict_probabilities(model, df.head(50), cfg)
    assert probabilities.shape == (50,)
    assert probabilities.dtype == np.float64


def test_invariant_probabilities_are_between_0_and_1(model, df, cfg):
    probabilities = predict_probabilities(model, df, cfg)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_pipeline_accepts_raw_rows(model, df, cfg):
    # One raw row, with text in `hotel`, an empty `agent` and `children`, and a column that the
    # model does not use. All preprocessing must be in the pipeline, not in a notebook cell before
    # it.
    raw = df.head(1).copy()
    raw["agent"] = np.nan
    raw["children"] = np.nan
    raw["something_unexpected"] = "ignore me"
    assert predict_probabilities(model, raw, cfg).shape == (1,)


def test_no_nan_predictions(model, df, cfg):
    # A model with empty values simply trains on. It fails silently, so you test it.
    assert not np.isnan(predict_probabilities(model, df, cfg)).any()


def test_example_file_can_be_predicted(model, cfg):
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)
    probabilities = predict_probabilities(model, new, cfg)

    assert probabilities.shape == (len(new),)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_persistence(model, df, cfg, tmp_path):
    # Arrange: save the model
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)

    # Act: load it again and predict
    reload = load_model(path)
    after = predict_probabilities(reload, df, cfg)

    # Assert: the same prediction as before
    np.testing.assert_allclose(after, predict_probabilities(model, df, cfg))


@pytest.mark.slow
def test_same_seed_same_model(df, cfg):
    first, _ = train(df, cfg)
    second, _ = train(df, cfg)
    np.testing.assert_allclose(
        predict_probabilities(first, df, cfg), predict_probabilities(second, df, cfg)
    )


def test_better_than_the_lower_limit(model_and_auc, cfg):
    # Not an exact value but a lower limit. A test that fails because the AUC goes from 0.731 to
    # 0.729 is thrown out by everyone within a week.
    _, auc = model_and_auc
    assert auc >= cfg["model"]["minimum_auc"]
