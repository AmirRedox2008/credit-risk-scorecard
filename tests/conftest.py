"""Shared fixtures for the test suite."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def synthetic_credit() -> pd.DataFrame:
    """Small synthetic credit-like dataset (y=1 is BAD, ~10% bad rate)."""
    X, y = make_classification(
        n_samples=4000, n_features=5, n_informative=4, n_redundant=1,
        weights=[0.90, 0.10], flip_y=0.02, random_state=7,
    )
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "AGE": np.clip(65 - X[:, 0] * 8, 18, 74),
        "INCOME": np.round(np.exp(X[:, 1] * 0.4) * 50_000 + 20_000),
        "EXT_SCORE": np.clip(0.72 - X[:, 2] * 0.05, 0.05, 0.95),
        "LOAN_TERM": np.clip(24 + X[:, 3] * 6, 6, 48),
        "GENDER": rng.choice(["M", "F"], 4000),
        "TARGET": y,
    })
    df.loc[rng.random(4000) < 0.08, "EXT_SCORE"] = np.nan
    return df
