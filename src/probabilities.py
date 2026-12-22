"""From a model and bookings to probabilities: one function, shared by training and prediction.

It is a separate module so src.train can use it without loading src.predict (the advice job).
`from src.predict import predict_probabilities` also works.
"""

import numpy as np
import pandas as pd

from .config import input_columns


def predict_probabilities(model, df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """The probability that a booking still cancels or becomes a no-show, one per booking."""
    return model.predict_proba(df[input_columns(cfg)])[:, 1]
