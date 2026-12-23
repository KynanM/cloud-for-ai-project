"""Do the documents contradict the results?

Not a test of a prediction, but of an invariant: every key figure in the text is the figure that the
scripts wrote to `results/`. If you change the code and run `python -m src.evaluate` again, you see
here which text is no longer right.
"""

import csv

import pandas as pd
import pytest

from src.config import PROJECT

# The documents with the full model comparison: every MAE, every euro and the AUC of the split must
# be in them. The README is a short front door and does not need that; the figures it does name are
# checked with an anchor (docs/evidence_semantic.csv) and by test_too_many_per_hotel_in_the_text.
DOCUMENTS = ["docs/model.md", "rapport/rapport.md", "docs/justification.md"]
REGISTER = PROJECT / "docs" / "evidence_register.csv"
# What a script makes but is not committed (logs/, models/), or is not a file.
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
    return {d: (PROJECT / d).read_text(encoding="utf-8") for d in DOCUMENTS}


def test_every_source_in_the_register_exists():
    # Arrange
    with REGISTER.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Act: every file that the register names as a source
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


def test_register_contains_only_traceable_figures():
    with REGISTER.open(encoding="utf-8") as f:
        statuses = {row["status"] for row in csv.DictReader(f)}
    assert statuses <= {"run and reproducible", "not run (rejected on theory)"}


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
def test_mae_in_the_text_is_that_of_the_evaluation(evaluation, texts, period, model):
    # Arrange
    value = evaluation.loc[(period, model), "mae"]

    # Act and Assert: the figure is in every document that compares the models
    for document, text in texts.items():
        mae = to_text(value, 2, document)
        assert mae in text, f"{document} does not give the MAE {mae} of {model} ({period})"


@pytest.mark.parametrize("model", ["rule_of_thumb", "boosting without country"])
def test_euros_on_the_test_in_the_text(evaluation, texts, model):
    euro = f"{evaluation.loc[('test', model), 'euro_per_full_night']:.0f}"
    for document, text in texts.items():
        assert euro in text, f"{document} does not give {euro} € for {model}"


def test_auc_of_the_split_in_the_text(texts):
    split = pd.read_csv(PROJECT / "results" / "audit" / "split.csv")
    logreg = split[split["model"] == "logreg"].set_index("split")["auc"]
    for value in (logreg["random"], logreg["in de tijd"]):
        for document, text in texts.items():
            auc = to_text(value, 3, document)
            assert auc in text, f"{document} does not give AUC {auc}"


def test_register_has_the_mae_of_the_evaluation(evaluation):
    with REGISTER.open(encoding="utf-8") as f:
        rows = {row["claim"]: row["value"] for row in csv.DictReader(f)}
    for period in ("validation", "test"):
        expected = " / ".join(
            f"{evaluation.loc[(period, m), 'mae']:.2f}"
            for m in ("rule_of_thumb", "logreg without country", "boosting without country")
        )
        assert rows[f"MAE {period} rule of thumb / logreg / boosting"] == expected


@pytest.mark.parametrize("period", ["validation", "test"])
def test_too_many_per_hotel_in_the_text(period):
    """An average over both hotels may not hide that one hotel is over the limit."""
    table = pd.read_csv(PROJECT / "results" / "evaluation.csv")
    rows = table[(table["period"] == period) & (table["model"] == "boosting without country")]
    per_hotel = rows.set_index("hotel")["too_many"]
    for document in ("README.md", "docs/justification.md"):
        text = (PROJECT / document).read_text(encoding="utf-8")
        for hotel in ("City Hotel", "Resort Hotel"):
            percent = f"{100 * per_hotel[hotel]:.0f} %"
            assert percent in text, f"{document} does not give {percent} ({hotel}, {period})"


def test_software_times_in_the_justification():
    """The times in section 8 of the justification are the repeated ones in software_models.csv.

    Not the micro-benchmark in model_comparison.csv: one timed call differs from run to run, so
    every reproduction would contradict the text (seen after a fresh clone).
    """
    table = pd.read_csv(PROJECT / "results" / "software" / "software_models.csv")
    text = (PROJECT / "docs" / "justification.md").read_text(encoding="utf-8")
    for _, row in table.iterrows():
        ms = f"{row['core_p95_ms']:.0f} ms |"
        assert ms in text, f"the justification does not give {ms} for {row['model']}"


# ------------------------------------------------------------------ semantic check

SEMANTIC = PROJECT / "docs" / "evidence_semantic.csv"
WINDOW = 12  # characters after the anchor in which the number has to be


def value_out_source(row: dict) -> float:
    table = pd.read_csv(PROJECT / row["file"])
    for condition in filter(None, row["filter"].split("&")):
        column, value = condition.split("=", 1)
        table = table[table[column].astype(str) == value]
    series_ = table[row["column"]].astype(float)
    assert len(series_), f"{row['id']}: no row in {row['file']} for {row['filter']}"
    operation = {
        "first": lambda r: r.iloc[0],
        "mean": lambda r: r.mean(),
        "max": lambda r: r.max(),
        "share_ge_0": lambda r: (r >= 0).mean(),
    }[row["operation"]]
    return float(operation(series_)) * float(row["scale"])


def stands_behind_the_anchor(row: dict, text: str) -> bool:
    spot = text.find(row["anchor"])
    assert spot >= 0, f"{row['id']}: anchor not found in {row['document']}"
    after = text[spot + len(row["anchor"]) : spot + len(row["anchor"]) + WINDOW]
    number = to_text(value_out_source(row), int(row["decimals"]), row["document"])
    expected = number + (row["behind"] or "")
    return after.startswith(expected)


def semantic_rows() -> list[dict]:
    with SEMANTIC.open(encoding="utf-8") as f:
        return [{k: (v or "") for k, v in r.items()} for r in csv.DictReader(f)]


@pytest.mark.parametrize("row", semantic_rows(), ids=lambda r: r["id"])
def test_the_right_number_in_the_right_place(row):
    text = (PROJECT / row["document"]).read_text(encoding="utf-8")
    expected = to_text(value_out_source(row), int(row["decimals"]), row["document"])
    assert stands_behind_the_anchor(row, text), (
        f"{row['document']}: {expected} should come after '{row['anchor']}' ({row['file']})"
    )


def test_a_mix_up_of_city_and_resort_is_noticed():
    # The same numbers, the wrong hotels: an ordinary search for "22 %" does not see that
    row = next(r for r in semantic_rows() if r["id"] == "risk-city-test-readme")
    text = (PROJECT / row["document"]).read_text(encoding="utf-8")
    swapped = text.replace(row["anchor"] + "22 %", row["anchor"] + "10 %")
    assert stands_behind_the_anchor(row, text)
    assert not stands_behind_the_anchor(row, swapped)
