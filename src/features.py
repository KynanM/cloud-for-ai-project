"""Small transformations inside the pipeline, as FunctionTransformer.

They live in their own module and not in src/train.py. `python -m src.train` runs that module as
`__main__`, and joblib would then store the function as `__main__.to_text`, which does not exist
when src.predict loads the model. From here they are always called `src.features.to_text`.
"""

import numpy as np
import pandas as pd


def to_text(X: pd.DataFrame) -> pd.DataFrame:
    """Categories as text, `agent` too: it is an id, not a number. Empty becomes "none"."""
    return X.astype(object).where(X.notna(), "none").astype(str)


def country_as_group(X: pd.DataFrame) -> pd.DataFrame:
    """PRT against the rest. Empty and unknown belong to the rest.

    There are too few bookings per country. Portugal is 23% of the bookings and cancels
    3.7 times as often as the rest.
    """
    return pd.DataFrame({"country": np.where(X["country"] == "PRT", "PRT", "rest")}, index=X.index)
