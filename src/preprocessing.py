"""Shared preprocessing utilities for the Home Credit dataset."""

import numpy as np
import pandas as pd


def replace_anomalies(df: pd.DataFrame, anomaly_values: dict) -> pd.DataFrame:
    """Replace documented sentinel values with NaN.

    Example: in Home Credit ``DAYS_EMPLOYED == 365243`` means "not employed /
    pensioner", not a person employed for a thousand years.
    """
    out = df.copy()
    for col, value in anomaly_values.items():
        if col in out.columns:
            out[col] = out[col].replace(value, np.nan)
    return out


def drop_high_missing(
    df: pd.DataFrame,
    threshold: float = 0.60,
    keep: tuple = ("TARGET", "SK_ID_CURR"),
) -> pd.DataFrame:
    """Drop columns whose missing share exceeds ``threshold``.

    Columns listed in ``keep`` are never dropped.
    """
    missing = df.isna().mean()
    to_drop = [c for c in missing[missing > threshold].index if c not in keep]
    return df.drop(columns=to_drop)


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Downcast numeric columns to the smallest dtype that holds them.

    Cuts memory of the 307k x 122 Home Credit frame roughly in half.
    """
    start_mb = df.memory_usage(deep=True).sum() / 1024**2
    out = df.copy()
    for col in out.columns:
        col_type = out[col].dtype
        if pd.api.types.is_integer_dtype(col_type):
            out[col] = pd.to_numeric(out[col], downcast="integer")
        elif pd.api.types.is_float_dtype(col_type):
            out[col] = pd.to_numeric(out[col], downcast="float")
    end_mb = out.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        print(f"Memory usage: {start_mb:.1f} MB -> {end_mb:.1f} MB "
              f"({100 * (start_mb - end_mb) / start_mb:.1f}% reduction)")
    return out


def load_application(path, verbose: bool = True) -> pd.DataFrame:
    """Load ``application_train.csv`` (or test) with reduced memory."""
    df = pd.read_csv(path)
    if verbose:
        print(f"Loaded {path}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return reduce_mem_usage(df, verbose=verbose)
