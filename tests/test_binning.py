"""Tests for the WOE/IV binner."""

import numpy as np
import pandas as pd
import pytest

from src.binning import WOEBinner


def test_woe_is_monotonic(synthetic_credit):
    binner = WOEBinner(max_bins=8, min_bin_rate=0.05, monotonic=True)
    binner.fit(synthetic_credit[["AGE", "EXT_SCORE"]], synthetic_credit["TARGET"])
    for col in ["AGE", "EXT_SCORE"]:
        woe = binner.woe_[col][: binner.n_bins_[col]]
        d = np.diff(woe)
        assert (d >= -1e-9).all() or (d <= 1e-9).all(), f"{col} WOE not monotonic"


def test_iv_positive_for_informative_feature(synthetic_credit):
    binner = WOEBinner()
    binner.fit(synthetic_credit[["EXT_SCORE"]], synthetic_credit["TARGET"])
    assert binner.iv_["EXT_SCORE"] > 0.2


def test_missing_values_get_their_own_bin(synthetic_credit):
    binner = WOEBinner()
    binner.fit(synthetic_credit[["EXT_SCORE"]], synthetic_credit["TARGET"])
    tbl = binner.tables_["EXT_SCORE"]
    assert "Missing" in tbl["bin"].values
    missing_row = tbl.loc[tbl["bin"] == "Missing"].iloc[0]
    assert missing_row["count"] > 0


def test_transform_handles_nan_and_unseen(synthetic_credit):
    binner = WOEBinner()
    binner.fit(synthetic_credit[["EXT_SCORE", "GENDER"]], synthetic_credit["TARGET"])
    X = pd.DataFrame({
        "EXT_SCORE": [0.5, np.nan, 0.9],
        "GENDER": ["M", "F", "UNKNOWN"],
    })
    out = binner.transform(X)
    assert out.shape == (3, 2)
    assert np.isfinite(out.to_numpy()).all()


def test_transform_ignores_extra_and_fills_missing_columns(synthetic_credit):
    binner = WOEBinner()
    binner.fit(synthetic_credit[["AGE", "EXT_SCORE"]], synthetic_credit["TARGET"])
    X = pd.DataFrame({"AGE": [30, 60]})  # EXT_SCORE missing entirely
    out = binner.transform(X)
    assert out["EXT_SCORE"].nunique() == 1  # constant missing-bin WOE
