"""Gedeelde fixtures: één keer data inlezen en één keer trainen, voor alle tests."""

import pytest

from src.config import load_config
from src.data import load_data, prepare
from src.train import train


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def raw(cfg):
    """De export zoals ze in de csv staat, gevalideerd."""
    return load_data(cfg["data"]["path"])


@pytest.fixture(scope="session")
def df(raw, cfg):
    """Opgeschoond en met label: wat het model ziet."""
    return prepare(raw, cfg)


@pytest.fixture(scope="session")
def model_and_auc(df, cfg):
    return train(df, cfg)


@pytest.fixture(scope="session")
def model(model_and_auc):
    return model_and_auc[0]
