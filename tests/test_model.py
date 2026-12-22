"""Test een model zonder te weten wat het exact moet voorspellen.

`assert result == expected` werkt hier niet: er is geen verwachte waarde. Wat je wél kan
vastleggen:

1. vorm en type van de output
2. invarianten: dingen die altijd waar moeten zijn
3. de pijplijn: ruwe invoer erin, voorspelling eruit, zonder te breken
4. persistentie: opgeslagen en teruggeladen geeft hetzelfde
5. reproduceerbaarheid: zelfde seed, zelfde model
6. een ondergrens: slechter dan dit mag niet naar productie
"""

import joblib
import numpy as np
import pytest

from src.data import load_data
from src.predict import load_model, predict_probabilities
from src.schema import INPUT_DATA
from src.train import train


def test_vorm_een_kans_per_boeking(model, df, cfg):
    probabilities = predict_probabilities(model, df.head(50), cfg)
    assert probabilities.shape == (50,)
    assert probabilities.dtype == np.float64


def test_invariant_kansen_liggen_tussen_0_en_1(model, df, cfg):
    probabilities = predict_probabilities(model, df, cfg)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_pijplijn_neemt_ruwe_rijen(model, df, cfg):
    # Eén ruwe rij, met tekst in `hotel`, een lege `agent` en `children`, en een kolom die
    # het model niet gebruikt. Alle voorbewerking moet in de pijplijn zitten, niet in een
    # notebookcel ervoor.
    raw = df.head(1).copy()
    raw["agent"] = np.nan
    raw["children"] = np.nan
    raw["something_unexpected"] = "negeer mij"
    assert predict_probabilities(model, raw, cfg).shape == (1,)


def test_geen_nan_voorspellingen(model, df, cfg):
    # Een model met lege waarden traint gewoon door. Het faalt stil, dus test je het.
    assert not np.isnan(predict_probabilities(model, df, cfg)).any()


def test_voorbeeldbestand_kan_worden_voorspeld(model, cfg):
    new = load_data(cfg["data"]["example"], validate_with=INPUT_DATA)
    probabilities = predict_probabilities(model, new, cfg)

    assert probabilities.shape == (len(new),)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_persistence(model, df, cfg, tmp_path):
    # Arrange: het model wegschrijven
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)

    # Act: terugladen en voorspellen
    reload = load_model(path)
    after = predict_probabilities(reload, df, cfg)

    # Assert: dezelfde voorspelling als ervoor
    np.testing.assert_allclose(after, predict_probabilities(model, df, cfg))


@pytest.mark.slow
def test_zelfde_seed_zelfde_model(df, cfg):
    first, _ = train(df, cfg)
    second, _ = train(df, cfg)
    np.testing.assert_allclose(
        predict_probabilities(first, df, cfg), predict_probabilities(second, df, cfg)
    )


def test_beter_dan_de_ondergrens(model_and_auc, cfg):
    # Geen exacte waarde, een ondergrens. Een test die faalt omdat de AUC van 0,731 naar
    # 0,729 gaat, gooit iedereen binnen de week weg.
    _, auc = model_and_auc
    assert auc >= cfg["model"]["minimum_auc"]
