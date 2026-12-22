"""Test de data, niet alleen de code. Garbage in, garbage out.

Elke test hieronder neemt de echte data, maakt er bewust iets aan stuk, en controleert dat
het schema het tegenhoudt. Een schema dat alles doorlaat, is geen schema.
"""

import pandas as pd
import pandera.errors
import pytest

from src import schema
from src.data import InvalidDataError, load_data, validate

LABEL_COLUMNS = ["reservation_status", "reservation_status_date"]


def test_echte_data_is_geldig(raw):
    schema.TRAINING.validate(raw)


def test_hernoemde_kolom_wordt_geweigerd(raw):
    broken = raw.rename(columns={"adr": "adr_eur"})
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


def test_prijs_in_cent_wordt_geweigerd(raw):
    # Het stilste soort fout: de kolom bestaat nog, het type klopt nog, de eenheid niet.
    broken = raw.assign(adr=raw["adr"] * 100)
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


def test_lead_time_in_weken_wordt_geweigerd(raw):
    # Per rij valt dit niet op: elke waarde blijft tussen 0 en drie jaar. De mediaan wel.
    broken = raw.assign(lead_time=raw["lead_time"] // 7)
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


@pytest.mark.parametrize("status", ["Canceled", "Check-Out"])
def test_iedereen_dezelfde_afloop_wordt_geweigerd(raw, status):
    # Per rij is elke status geldig. Alleen het aandeel over de hele export verraadt het.
    broken = raw.assign(reservation_status=status)
    with pytest.raises(pandera.errors.SchemaError, match="share of cancellations"):
        schema.TRAINING.validate(broken)


def test_te_weinig_annulaties_wordt_geweigerd(raw):
    # Een export waaruit de meeste annulaties gefilterd zijn: nog 10 % over
    cancellations = raw[raw["reservation_status"] != "Check-Out"]
    broken = pd.concat(
        [
            raw[raw["reservation_status"] == "Check-Out"],
            cancellations.sample(frac=0.15, random_state=0),
        ]
    )
    assert (broken["reservation_status"] != "Check-Out").mean() < 0.20
    with pytest.raises(pandera.errors.SchemaError, match="share of cancellations"):
        schema.TRAINING.validate(broken)


def test_laad_data_zegt_welke_controle_faalt(raw, tmp_path):
    # Arrange: een csv waarin iedereen geannuleerd heeft
    path = tmp_path / "only_cancellations.csv"
    raw.assign(reservation_status="Canceled").to_csv(path, index=False)

    # Act en Assert: geen muur tekst, maar de naam van de controle
    with pytest.raises(
        InvalidDataError, match="share of cancellations and no-shows is not between"
    ):
        load_data(path)


def test_voorspellen_controleert_het_aandeel_niet(raw):
    # Bij voorspellen is er geen afloop, en een handvol boekingen heeft geen aandeel
    schema.INPUT_DATA.validate(raw.head(5).drop(columns=LABEL_COLUMNS))


def test_onbekend_hotel_wordt_geweigerd(raw):
    broken = raw.copy()
    broken.loc[0, "hotel"] = "Airport Hotel"
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(broken)


@pytest.mark.parametrize("column", ["hotel", "lead_time", "adr", "deposit_type", "agent"])
def test_ontbrekende_kolom_wordt_geweigerd(raw, column):
    with pytest.raises(pandera.errors.SchemaError):
        schema.TRAINING.validate(raw.drop(columns=[column]))


def test_voorspellen_vraagt_geen_eindstatus(raw):
    # Bij het voorspellen ken je de afloop nog niet. Het invoerschema mag ze niet eisen.
    schema.INPUT_DATA.validate(raw.drop(columns=LABEL_COLUMNS))


def test_opschoning_laat_alleen_boekingen_binnen_scope_over(df, cfg):
    lines = cfg["cleaning"]
    assert (df["deposit_type"] != lines["excluded_deposit"]).all()
    assert df["adr"].between(lines["adr_min"], lines["adr_max"], inclusive="neither").all()
    assert (df["stays_in_weekend_nights"] + df["stays_in_week_nights"] > 0).all()


def test_label_is_nul_of_een(df, cfg):
    assert set(df[cfg["target"]].unique()) == {0, 1}


def test_voorbeeldbestand_is_geldige_invoer(cfg):
    load_data(cfg["data"]["example"], validate_with=schema.INPUT_DATA)


def test_meerdere_fouten_tegelijk_een_regel_per_controle(raw):
    # Arrange: drie controles tegelijk stuk, één ervan op twee rijen
    broken = raw.head(200).assign(reservation_status="Canceled")
    broken.loc[0:1, "hotel"] = "Airport Hotel"
    broken.loc[2, "adr"] = 50000.0

    # Act
    with pytest.raises(InvalidDataError) as error:
        validate(broken, schema.TRAINING, "broken.csv")

    # Assert: de tekst voor de opdrachtregel en de lijst voor de API zeggen hetzelfde
    assert str(error.value) == (
        "broken.csv does not match the schema:\n"
        "  adr: less_than(10000), 1 rows wrong, e.g. 50000.0\n"
        "  hotel: isin(['City Hotel', 'Resort Hotel']), 2 rows wrong, e.g. Airport Hotel\n"
        "  reservation_status: share of cancellations and no-shows is not between 20 and 50%,"
        " 1 rows wrong, e.g. False"
    )
    assert error.value.errors == [
        {"column": "adr", "check": "less_than(10000)", "rows": 1, "examples": ["50000.0"]},
        {
            "column": "hotel",
            "check": "isin(['City Hotel', 'Resort Hotel'])",
            "rows": 2,
            "examples": ["Airport Hotel"],
        },
        {
            "column": "reservation_status",
            "check": "share of cancellations and no-shows is not between 20 and 50%",
            "rows": 1,
            "examples": ["False"],
        },
    ]
