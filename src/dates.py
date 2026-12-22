"""The arrival date, in one place.

Has no dependencies inside the package, so data.py, schema.py and scope.py can all import it
without a cycle (data imports schema and scope). `from src.data import arrival_date` also works:
data.py imports it from here.
"""

import pandas as pd


def arrival_date(df: pd.DataFrame, invalid_becomes_empty: bool = False) -> pd.Series:
    """The arrival date from the three separate columns of the export.

    `invalid_becomes_empty=True` turns a date that does not exist (31 February) into an empty
    value instead of an error, so the schema can report it as a check.
    """
    return pd.to_datetime(
        df["arrival_date_year"].astype(str)
        + "-"
        + df["arrival_date_month"].astype(str)
        + "-"
        + df["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
        errors="coerce" if invalid_becomes_empty else "raise",
    )
