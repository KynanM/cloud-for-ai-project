"""Shared fixtures: read the data once and train once, for all tests."""

import pytest

from src.config import load_config
from src.data import load_data, prepare
from src.train import train


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def raw(cfg):
    """The export as it is in the CSV, validated."""
    return load_data(cfg["data"]["path"])


@pytest.fixture(scope="session")
def df(raw, cfg):
    """Cleaned and with a label: what the model sees."""
    return prepare(raw, cfg)


@pytest.fixture(scope="session")
def model_and_auc(df, cfg):
    return train(df, cfg)


@pytest.fixture(scope="session")
def model(model_and_auc):
    return model_and_auc[0]
