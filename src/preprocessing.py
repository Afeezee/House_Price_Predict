"""
Shared cleaning / feature-engineering logic.
Kept in one place so training and monitoring never drift apart in how
they prepare data — a common source of bugs in real monitoring systems.
"""

import numpy as np
import pandas as pd

NUMERIC_COLS = ["bedrooms", "bathrooms", "toilets", "parking_space"]
CATEGORICAL_COLS = ["title", "state", "town_grouped"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

PRICE_FLOOR = 2_000_000
RARE_TOWN_MIN_COUNT = 10


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.drop_duplicates().reset_index(drop=True)

    ceiling = df["price"].quantile(0.995)
    df = df[(df["price"] >= PRICE_FLOOR) & (df["price"] <= ceiling)].reset_index(drop=True)
    return df


def bucket_rare_towns(df: pd.DataFrame, known_towns: set | None = None) -> pd.DataFrame:
    """
    known_towns: the set of towns considered "common" at TRAIN time. Pass
    this in at inference/monitoring time so a town's bucket assignment
    doesn't change depending on which batch it happens to appear in.
    """
    df = df.copy()
    if known_towns is None:
        counts = df["town"].value_counts()
        known_towns = set(counts[counts >= RARE_TOWN_MIN_COUNT].index)
    df["town_grouped"] = df["town"].where(df["town"].isin(known_towns), "Other")
    return df, known_towns


def add_log_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_price"] = np.log1p(df["price"])
    return df


def prepare_training_data(path: str):
    df = load_and_clean(path)
    df, known_towns = bucket_rare_towns(df)
    df = add_log_target(df)
    return df, known_towns


def prepare_inference_data(df_raw: pd.DataFrame, known_towns: set) -> pd.DataFrame:
    """Apply the SAME transformations fitted at training time to new data."""
    df, _ = bucket_rare_towns(df_raw, known_towns=known_towns)
    return df
