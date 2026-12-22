"""Rolling origin: several evaluation blocks in time, each with the same embargo as the split.

One validation block (Q1 2017, winter) is a narrow basis for choosing a model. Here every model is
measured on four consecutive quarters, each time trained on everything before the embargo of that
quarter. The test period (from April 2017) stays out of it.

The embargo formula is that of `limits()` in src/train.py: a booking may only be in the training
set if its outcome is known at the first decision date of the evaluation block (horizon_days before
the first arrival, plus one day for the no-shows).
"""

from dataclasses import dataclass

import pandas as pd

from .data import arrival_date


def embargo_end(start, cfg: dict) -> pd.Timestamp:
    """The last arrival date that may be used to train for a block that begins on `start`."""
    embargo = pd.Timedelta(days=cfg["label"]["horizon_days"] + 1)
    return pd.Timestamp(start) - embargo - pd.Timedelta(days=1)


@dataclass
class Fold:
    name: str
    begin: pd.Timestamp
    end: pd.Timestamp
    train_end: pd.Timestamp
    train: pd.DataFrame
    measure: pd.DataFrame


def folds(df: pd.DataFrame, cfg: dict) -> list[Fold]:
    """One fold per block in `rolling.evaluation_blocks`. No block touches the test period."""
    arrival = arrival_date(df)
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    out = []
    for begin, end in cfg["rolling"]["evaluation_blocks"]:
        begin, end = pd.Timestamp(begin), pd.Timestamp(end)
        if end >= test_start:
            raise ValueError(f"Block {begin:%Y-%m-%d}–{end:%Y-%m-%d} overlaps the test period")
        limit = embargo_end(begin, cfg)
        out.append(
            Fold(
                name=f"{begin:%Y-%m}",
                begin=begin,
                end=end,
                train_end=limit,
                train=df[arrival <= limit],
                measure=df[arrival.between(begin, end)],
            )
        )
    return out
