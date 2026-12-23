"""Error behaviour (E2): does every invalid or unusual input get the right answer?

python -m benchmarks.bench_error_behaviour

One list of cases, two channels: the API (POST /advice, with FastAPI's TestClient in this process)
and the command line (python -m src.predict as a separate process). Per case: what was expected,
what the system did, the status or exit code, the start of the message and how long it took. Writes
results/software/error_behaviour.csv. tests/test_error_behaviour.py checks the same list.
"""

import copy
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src import schema
from src.config import PROJECT, load_config
from src.data import load_data

NIGHT = "2017-08-15"
AS_OF = "2017-07-16"
OUT = PROJECT / "results" / "software" / "error_behaviour.csv"


@dataclass
class Case:
    name: str
    expected: str  # advies | advies+uitsluiting | weigering
    http: int
    cli: int | None  # exit code; None: no command line variant
    fragment: str = ""  # must be in the message or the reason
    reason: str | None = None  # when excluded: the reason of row 0
    change: object = None  # function on the list of bookings
    body: object = None  # function that makes the full request (for JSON errors)
    extra: dict = field(default_factory=dict)  # extra fields in the request and on the command line


def set_values(row: int, **fields):
    """A case that changes fields of one booking."""

    def change(bookings):
        """Change the bookings of the request as the case asks."""
        bookings[row].update(fields)
        return bookings

    return change


def mixed(bookings):
    """Every tenth booking becomes Non Refund: a request that is partly out of scope."""
    for i in range(0, len(bookings), 10):
        bookings[i]["deposit_type"] = "Non Refund"
    return bookings


def everything(**fields):
    """A case that changes fields of every booking."""

    def change(bookings):
        """Change the bookings of the request as the case asks."""
        for b in bookings:
            b.update(fields)
        return bookings

    return change


def without(field):
    """A case in which a column is missing."""

    def change(bookings):
        """Change the bookings of the request as the case asks."""
        for b in bookings:
            b.pop(field, None)
        return bookings

    return change


CASES = [
    Case("valid", "advice", 200, 0),
    Case(
        "non_refund",
        "advies+uitsluiting",
        200,
        0,
        reason="non_refund",
        change=set_values(0, deposit_type="Non Refund"),
    ),
    Case(
        "lead_time_10",
        "advies+uitsluiting",
        200,
        0,
        reason="lead_time_below_horizon",
        change=set_values(0, lead_time=10),
    ),
    Case(
        "zero_nights",
        "advies+uitsluiting",
        200,
        0,
        reason="zero_nights",
        change=set_values(0, stays_in_weekend_nights=0, stays_in_week_nights=0),
    ),
    Case(
        "adr_negative",
        "advies+uitsluiting",
        200,
        0,
        reason="adr_too_low",
        change=set_values(0, adr=-5.0),
    ),
    Case(
        "adr_1500",
        "advies+uitsluiting",
        200,
        0,
        reason="adr_too_high",
        change=set_values(0, adr=1500.0),
    ),
    Case("mixed_10_procent", "advies+uitsluiting", 200, 0, reason="non_refund", change=mixed),
    Case("without_country", "advice", 200, 0, change=without("country")),
    Case("unknown_agent", "advice", 200, 0, change=set_values(0, agent=99999.0)),
    Case("lege_items", "rejection", 422, 1, fragment="bookings", change=lambda b: []),
    Case(
        "february_31",
        "rejection",
        422,
        1,
        fragment="arrival date",
        change=set_values(0, arrival_date_month="February", arrival_date_day_of_month=31),
    ),
    Case(
        "unknown_segment",
        "rejection",
        422,
        1,
        fragment="market_segment",
        change=set_values(0, market_segment="Aerospace"),
    ),
    Case(
        "hotel_unknown", "rejection", 422, 1, fragment="hotel", change=set_values(0, hotel="Motel")
    ),
    Case(
        "wrong_type",
        "rejection",
        422,
        1,
        fragment="lead_time",
        change=set_values(0, lead_time="many"),
    ),
    Case(
        "as_of_error",
        "rejection",
        422,
        1,
        fragment="as_of_not_contract_a",
        extra={"as_of": "2017-08-01"},
    ),
    Case(
        "everything_out_of_scope",
        "rejection",
        422,
        1,
        fragment="everything_out_of_scope",
        change=everything(deposit_type="Non Refund"),
    ),
    Case(
        "no_portfolio",
        "rejection",
        422,
        1,
        fragment="no_portfolio",
        extra={"night": "2017-12-01", "as_of": "2017-11-01"},
    ),
    Case(
        "no_json",
        "rejection",
        422,
        None,
        fragment="invalid input",
        body=lambda b: b"{geen json",
    ),
]


def bookings() -> list[dict]:
    """The valid example bookings, as a list of dicts: the basis of every case."""
    cfg = load_config()
    df = load_data(cfg["data"]["example"], validate_with=None)
    return json.loads(df[list(schema.INPUT_DATA.columns)].to_json(orient="records"))


def request(case: Case, basis: list[dict]) -> tuple[dict, list[dict]]:
    """The request of a case: the changed bookings, night and as_of."""
    items = copy.deepcopy(basis)
    if case.change is not None:
        items = case.change(items)
    body = {"night": NIGHT, "as_of": AS_OF, "bookings": items, **case.extra}
    return body, items


def via_api(client, case: Case, basis: list[dict]) -> dict:
    """Send a case to POST /advice and describe the answer."""
    body, _ = request(case, basis)
    start = time.perf_counter()
    if case.body is not None:
        response = client.post(
            "/advice", content=case.body(basis), headers={"content-type": "application/json"}
        )
    else:
        response = client.post("/advice", json=body)
    duration = (time.perf_counter() - start) * 1000
    content = response.json()
    excluded = content.get("excluded", []) if response.status_code == 200 else []
    if response.status_code == 200:
        received = "advies+uitsluiting" if excluded else "advice"
    else:
        received = "rejection"
    return {
        "channel": "api",
        "status": response.status_code,
        "received": received,
        "message": json.dumps(content, ensure_ascii=False)[:300],
        "reason_row0": next((u["reason"] for u in excluded if u["row"] == 0), None),
        "n_excluded": len(excluded),
        "traceback": "Traceback" in response.text,
        "duration_ms": round(duration, 2),
    }


def cli_outcome(run, output: Path, duration: float) -> dict:
    """What the command line returned: advice, advice with exclusions, or a refusal."""
    excluded_path = Path(f"{output}.excluded.csv")
    excluded = pd.read_csv(excluded_path) if excluded_path.exists() else pd.DataFrame()
    if run.returncode == 0:
        received = "advies+uitsluiting" if len(excluded) else "advice"
    else:
        received = "rejection"
    row0 = excluded[excluded["row"] == 0]["reason"] if len(excluded) else []
    return {
        "channel": "cli",
        "status": run.returncode,
        "received": received,
        "message": (run.stderr.strip().splitlines() or [""])[-1][:300],
        "reason_row0": row0.iloc[0] if len(row0) else None,
        "n_excluded": len(excluded),
        "traceback": "Traceback" in run.stderr,
        "duration_ms": round(duration, 2),
    }


def via_cli(case: Case, basis: list[dict], tmp: Path) -> dict | None:
    """A case as CSV to python -m src.predict; None if it has no command line variant."""
    if case.cli is None:
        return None
    body, items = request(case, basis)
    input_data, output = tmp / f"{case.name}.csv", tmp / f"{case.name}_advice.csv"
    columns = list(schema.INPUT_DATA.columns)
    df = pd.DataFrame(items, columns=[k for k in columns if not items or k in items[0]])
    df.to_csv(input_data, index=False)
    command = [
        sys.executable, "-m", "src.predict", str(input_data),
        "--night", body["night"], "--as-of", body["as_of"], "--output", str(output),
    ]  # fmt: skip
    start = time.perf_counter()
    run = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=300)
    return cli_outcome(run, output, (time.perf_counter() - start) * 1000)


def assess(case: Case, outcome: dict) -> bool:
    """Does the behaviour match what the case expects (status, reason, no traceback)?"""
    expected_status = case.http if outcome["channel"] == "api" else case.cli
    ok = outcome["received"] == case.expected and outcome["status"] == expected_status
    if case.reason is not None:
        ok &= outcome["reason_row0"] == case.reason
    if case.fragment and outcome["channel"] == "api":
        ok &= case.fragment in outcome["message"]
    ok &= not (outcome["channel"] == "api" and outcome["traceback"])
    return bool(ok)


def main() -> pd.DataFrame:
    """python -m benchmarks.bench_error_behaviour: every case through the API and the
    command line.
    """
    from fastapi.testclient import TestClient

    from src.serving.api import app

    basis = bookings()
    rows = []
    with (
        TestClient(app, raise_server_exceptions=False) as client,
        tempfile.TemporaryDirectory() as t,
    ):
        for case in CASES:
            for outcome in (via_api(client, case, basis), via_cli(case, basis, Path(t))):
                if outcome is None:
                    continue
                rows.append(
                    {
                        "case": case.name,
                        "expected": case.expected,
                        **outcome,
                        "correct": assess(case, outcome),
                    }
                )
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    sys.stdout.write(table.drop(columns="message").to_string(index=False) + "\n")
    sys.stdout.write(f"\n{int(table['correct'].sum())} of {len(table)} are right\n")
    return table


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
