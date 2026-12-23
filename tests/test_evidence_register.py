"""Spreken de documenten de resultaten niet tegen?

Geen test op een voorspelling, wel op een invariant: elk kerncijfer dat in de tekst staat, is het
cijfer dat de scripts in `results/` geschreven hebben. Wie de code verandert en
`python -m src.evaluate` opnieuw draait, ziet hier welke tekst niet meer klopt.
"""

import csv

import pandas as pd
import pytest

from src.config import PROJECT

# De documenten met de volledige modelvergelijking: elke MAE, elke euro en de AUC van de split
# moeten erin staan. De README is een korte voordeur en hoeft dat niet; wat ze wel noemt, wordt
# met een anker gecontroleerd (docs/evidence_semantic.csv) en door test_te_veel_per_hotel.
DOCUMENTEN = ["docs/model.md", "rapport/rapport.md", "docs/justification.md"]
REGISTER = PROJECT / "docs" / "evidence_register.csv"
# Wat een script maakt maar niet gecommit wordt (logs/, models/), of geen bestand is.
NOT_COMMITTED = ("logs/", "models/", "notebook", "configs/default.yaml")
# These documents are in Dutch and write a decimal comma. The others are in English.
DUTCH = ("rapport/rapport.md", "docs/justification.md")


def to_text(value: float, decimals: int, document: str) -> str:
    """The number as the document writes it, with − (U+2212) as the minus sign.

    English: 1,234.5. Dutch: 1 234,5.
    """
    text = f"{abs(value):,.{decimals}f}"
    if document in DUTCH:
        text = text.replace(",", " ").replace(".", ",")
    return ("−" if round(value, decimals) < 0 else "") + text


@pytest.fixture(scope="module")
def evaluation() -> pd.DataFrame:
    table = pd.read_csv(PROJECT / "results" / "evaluation.csv")
    return table[table["hotel"] == "both"].set_index(["period", "model"])


@pytest.fixture(scope="module")
def texts() -> dict[str, str]:
    return {d: (PROJECT / d).read_text(encoding="utf-8") for d in DOCUMENTEN}


def test_elke_bron_in_het_register_bestaat():
    # Arrange
    with REGISTER.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Act: elk bestand dat het register als bron noemt
    missing = []
    for row in rows:
        for source in row["source"].split(";"):
            path = source.strip().split(" ")[0]
            if path.startswith(NOT_COMMITTED) or "/" not in path:
                continue
            if not (PROJECT / path).exists():
                missing.append((row["claim"], path))

    # Assert
    assert not missing


def test_register_bevat_alleen_herleidbare_cijfers():
    with REGISTER.open(encoding="utf-8") as f:
        statuses = {row["status"] for row in csv.DictReader(f)}
    assert statuses <= {"uitgevoerd en reproduceerbaar", "niet uitgevoerd (afgewezen op theorie)"}


@pytest.mark.parametrize(
    ("period", "model"),
    [
        ("validation", "rule_of_thumb"),
        ("validation", "logreg without country"),
        ("validation", "boosting without country"),
        ("test", "rule_of_thumb"),
        ("test", "logreg without country"),
        ("test", "boosting without country"),
    ],
)
def test_mae_in_de_tekst_is_die_uit_evaluatie(evaluation, texts, period, model):
    # Arrange
    value = evaluation.loc[(period, model), "mae"]

    # Act en Assert: het cijfer staat in elk document dat de modellen vergelijkt
    for document, text in texts.items():
        mae = to_text(value, 2, document)
        assert mae in text, f"{document} noemt de MAE {mae} van {model} ({period}) niet"


@pytest.mark.parametrize("model", ["rule_of_thumb", "boosting without country"])
def test_euro_op_de_test_in_de_tekst(evaluation, texts, model):
    euro = f"{evaluation.loc[('test', model), 'euro_per_full_night']:.0f}"
    for document, text in texts.items():
        assert euro in text, f"{document} noemt {euro} € voor {model} niet"


def test_auc_van_de_split_in_de_tekst(texts):
    split = pd.read_csv(PROJECT / "results" / "audit" / "split.csv")
    logreg = split[split["model"] == "logreg"].set_index("split")["auc"]
    for value in (logreg["random"], logreg["in de tijd"]):
        for document, text in texts.items():
            auc = to_text(value, 3, document)
            assert auc in text, f"{document} noemt AUC {auc} niet"


def test_register_heeft_de_mae_uit_evaluatie(evaluation):
    with REGISTER.open(encoding="utf-8") as f:
        rows = {row["claim"]: row["value"] for row in csv.DictReader(f)}
    for period in ("validation", "test"):
        expected = " / ".join(
            f"{evaluation.loc[(period, m), 'mae']:.2f}"
            for m in ("rule_of_thumb", "logreg without country", "boosting without country")
        )
        assert rows[f"MAE {period} rule of thumb / logreg / boosting"] == expected


@pytest.mark.parametrize("period", ["validation", "test"])
def test_te_veel_per_hotel_in_de_tekst(period):
    """Een gepoold gemiddelde mag de overschrijding in één hotel niet verbergen."""
    table = pd.read_csv(PROJECT / "results" / "evaluation.csv")
    rows = table[(table["period"] == period) & (table["model"] == "boosting without country")]
    per_hotel = rows.set_index("hotel")["too_many"]
    for document in ("README.md", "docs/justification.md"):
        text = (PROJECT / document).read_text(encoding="utf-8")
        for hotel in ("City Hotel", "Resort Hotel"):
            percent = f"{100 * per_hotel[hotel]:.0f} %"
            assert percent in text, f"{document} noemt te veel {percent} ({hotel}, {period}) niet"


def test_softwaretijden_in_de_verantwoording():
    """De tijden in verantwoording §8 zijn de herhaalde metingen uit software_models.csv.

    Niet de microbenchmark uit model_comparison.csv: één getimede aanroep verschilt van run tot
    run, zodat elke reproductie de tekst zou tegenspreken (gezien na een verse clone).
    """
    table = pd.read_csv(PROJECT / "results" / "software" / "software_models.csv")
    text = (PROJECT / "docs" / "justification.md").read_text(encoding="utf-8")
    for _, row in table.iterrows():
        ms = f"{row['core_p95_ms']:.0f} ms |"
        assert ms in text, f"verantwoording noemt {ms} voor {row['model']} niet"


# ------------------------------------------------------------------ semantische controle (taak 6.1)

SEMANTISCH = PROJECT / "docs" / "evidence_semantic.csv"
WINDOW = 12  # tekens na het anker waarin het getal moet staan


def value_out_source(row: dict) -> float:
    table = pd.read_csv(PROJECT / row["file"])
    for condition in filter(None, row["filter"].split("&")):
        column, value = condition.split("=", 1)
        table = table[table[column].astype(str) == value]
    series_ = table[row["column"]].astype(float)
    assert len(series_), f"{row['id']}: geen rij in {row['file']} voor {row['filter']}"
    operation = {
        "first": lambda r: r.iloc[0],
        "mean": lambda r: r.mean(),
        "max": lambda r: r.max(),
        "share_ge_0": lambda r: (r >= 0).mean(),
    }[row["operation"]]
    return float(operation(series_)) * float(row["scale"])


def stands_behind_the_anchor(row: dict, text: str) -> bool:
    spot = text.find(row["anchor"])
    assert spot >= 0, f"{row['id']}: anker niet gevonden in {row['document']}"
    after = text[spot + len(row["anchor"]) : spot + len(row["anchor"]) + WINDOW]
    number = to_text(value_out_source(row), int(row["decimals"]), row["document"])
    expected = number + (row["behind"] or "")
    return after.startswith(expected)


def semantic_rows() -> list[dict]:
    with SEMANTISCH.open(encoding="utf-8") as f:
        return [{k: (v or "") for k, v in r.items()} for r in csv.DictReader(f)]


@pytest.mark.parametrize("row", semantic_rows(), ids=lambda r: r["id"])
def test_het_juiste_getal_op_de_juiste_plek(row):
    text = (PROJECT / row["document"]).read_text(encoding="utf-8")
    expected = to_text(value_out_source(row), int(row["decimals"]), row["document"])
    assert stands_behind_the_anchor(row, text), (
        f"{row['document']}: na '{row['anchor']}' hoort {expected} te staan ({row['file']})"
    )


def test_een_verwisseling_van_city_en_resort_valt_op():
    # Zelfde getallen, verkeerde hotels: een gewone zoektocht naar "22 %" ziet dat niet
    row = next(r for r in semantic_rows() if r["id"] == "risk-city-test-readme")
    text = (PROJECT / row["document"]).read_text(encoding="utf-8")
    swapped = text.replace(row["anchor"] + "22 %", row["anchor"] + "10 %")
    assert stands_behind_the_anchor(row, text)
    assert not stands_behind_the_anchor(row, swapped)
