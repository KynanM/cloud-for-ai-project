"""De scope: training en voorspellen delen dezelfde grens van het toepassingsdomein.

Taak 2.1 en 2.2. Getest: dezelfde predikaten als clean(), elke reden apart, contract A
voor het verzoek als geheel, en het beleid exclude tegenover weiger.
"""

import copy

import pandas as pd
import pytest

from src.data import clean, load_data
from src.scope import (
    REASONS,
    OutOfScopeError,
    check_scope,
    within_cleaning,
)

NIGHT = pd.Timestamp("2017-08-15")
AS_OF = pd.Timestamp("2017-07-16")


@pytest.fixture(scope="module")
def example(cfg):
    return load_data(cfg["data"]["example"], validate_with=None)


def test_opschoning_en_scope_gebruiken_dezelfde_regels(raw, cfg):
    # Op de volledige export: clean() houdt precies de rijen binnen de opschoning over
    assert clean(raw, cfg).index.equals(raw[within_cleaning(raw, cfg)].index)


def test_het_voorbeeld_valt_volledig_binnen_scope(example, cfg):
    within, excluded = check_scope(example, cfg, NIGHT, AS_OF)
    assert len(within) == len(example)
    assert excluded.empty


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("deposit_type", "Non Refund", "non_refund"),
        ("adr", -5.0, "adr_too_low"),
        ("adr", 0.0, "adr_too_low"),
        ("adr", 1500.0, "adr_too_high"),
        ("lead_time", 10, "lead_time_below_horizon"),
    ],
)
def test_elke_reden_apart(example, cfg, column, value, reason):
    df = example.copy()
    df.loc[0, column] = value
    within, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert len(within) == len(df) - 1
    assert excluded.to_dict(orient="records") == [{"row": 0, "reason": reason}]


def test_nul_nachten(example, cfg):
    df = example.copy()
    df.loc[0, ["stays_in_weekend_nights", "stays_in_week_nights"]] = 0
    _, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert excluded["reason"].tolist() == ["zero_nights"]


def test_een_boeking_buiten_de_nacht_telt_niet_mee_maar_is_niet_uitgesloten(example, cfg):
    # Een export bevat ook boekingen die later aankomen. Ze zijn geldig, alleen niet voor deze nacht
    df = example.copy()
    df.loc[0, ["arrival_date_month", "arrival_date_day_of_month"]] = ["August", 30]
    within, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert len(within) == len(df)
    assert excluded.empty


def test_al_aangekomen_voor_het_beslismoment(example, cfg):
    df = example.copy()
    df.loc[0, ["arrival_date_month", "arrival_date_day_of_month"]] = ["July", 1]
    df.loc[0, ["stays_in_weekend_nights", "stays_in_week_nights"]] = [10, 40]
    _, excluded = check_scope(df, cfg, NIGHT, AS_OF)
    assert excluded["reason"].tolist() == ["already_arrived"]


def test_as_of_moet_contract_a_volgen(example, cfg):
    with pytest.raises(OutOfScopeError) as error:
        check_scope(example, cfg, NIGHT, NIGHT - pd.Timedelta(days=10))
    assert error.value.reason == "as_of_not_contract_a"


def test_zonder_as_of_wordt_contract_a_aangenomen(example, cfg):
    within, _ = check_scope(example, cfg, NIGHT, None)
    assert len(within) == len(example)


def test_een_nacht_zonder_portefeuille_wordt_geweigerd(example, cfg):
    later = pd.Timestamp("2017-12-01")
    with pytest.raises(OutOfScopeError) as error:
        check_scope(example, cfg, later, later - pd.Timedelta(days=30))
    assert error.value.reason in {"no_portfolio", "everything_out_of_scope"}


def test_alles_buiten_scope_wordt_geweigerd(example, cfg):
    df = example.copy()
    df["deposit_type"] = "Non Refund"
    with pytest.raises(OutOfScopeError) as error:
        check_scope(df, cfg, NIGHT, AS_OF)
    assert error.value.reason == "everything_out_of_scope"


def test_leeg_wordt_geweigerd(example, cfg):
    with pytest.raises(OutOfScopeError) as error:
        check_scope(example.head(0), cfg, NIGHT, AS_OF)
    assert error.value.reason == "empty"


def test_beleid_weiger(example, cfg):
    strict = copy.deepcopy(cfg)
    strict["inference"] = {"out_of_scope": "reject"}
    df = example.copy()
    df.loc[0, "adr"] = 1500.0
    with pytest.raises(OutOfScopeError) as error:
        check_scope(df, strict, NIGHT, AS_OF)
    assert error.value.reason == "out_of_scope"


def test_redenen_zijn_vast():
    # De API en de documentatie (docs/inputcontract.md) noemen deze codes
    assert REASONS == [
        "non_refund",
        "adr_too_low",
        "adr_too_high",
        "zero_nights",
        "lead_time_below_horizon",
        "already_arrived",
    ]
