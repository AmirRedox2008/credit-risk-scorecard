"""Tests for the scorecard scaling maths."""

import numpy as np
import pandas as pd
import pytest

from src.binning import WOEBinner
from src.scorecard import Scorecard, decision_band


@pytest.fixture(scope="module")
def fitted(synthetic_credit):
    binner = WOEBinner(max_bins=8)
    binner.fit(synthetic_credit[["AGE", "INCOME", "EXT_SCORE", "GENDER"]],
               synthetic_credit["TARGET"])
    Xw = binner.transform(synthetic_credit[["AGE", "INCOME", "EXT_SCORE", "GENDER"]])
    sc = Scorecard(pdo=20, base_score=600, base_odds_good=19.0)
    sc.fit(Xw, synthetic_credit["TARGET"])
    return binner, sc


def test_all_coefficients_negative(fitted):
    _, sc = fitted
    assert all(c < 0 for c in sc.coefficients_.values()), sc.coefficients_


def test_score_at_base_odds_is_base_score(fitted):
    _, sc = fitted
    f = sc.kept_features_[0]
    coef = sc.coefficients_[f]
    X = pd.DataFrame(0.0, index=[0], columns=sc.kept_features_)
    # place the borrower exactly at odds BAD:GOOD = 1:19
    z_target = np.log(1.0 / sc.base_odds_good)
    X[f] = (z_target - sc.intercept_) / coef
    s = float(sc.score_points_continuous(X)[0])
    assert abs(s - sc.base_score) < 1e-6


def test_doubling_odds_adds_pdo_points(fitted):
    _, sc = fitted
    f = list(sc.coefficients_.keys())[0]
    coef = sc.coefficients_[f]
    X1 = pd.DataFrame(0.0, index=[0], columns=sc.kept_features_)
    X2 = X1.copy()
    X2[f] = np.log(2.0) / coef  # log-odds shift of exactly ln(2)
    s1 = sc.score_points_continuous(X1)
    s2 = sc.score_points_continuous(X2)
    assert abs((float(s1[0]) - float(s2[0])) - 20.0) < 1e-6


def test_riskier_input_yields_lower_score(fitted):
    binner, sc = fitted
    woe_age = binner.woe_["AGE"]
    # higher WOE = safer bin (more goods) - so safe is the max
    safe, risky = woe_age.max(), woe_age.min()
    X = pd.DataFrame(0.0, index=[0, 1], columns=sc.kept_features_)
    X["AGE"] = [safe, risky]
    s = sc.score(X)
    assert s[0] > s[1]


def test_points_table_roundtrip(fitted):
    binner, sc = fitted
    tbl = sc.points_table(binner)
    assert tbl["points"].notna().all()
    assert tbl["feature"].nunique() == len(sc.kept_features_)


def test_decision_band():
    assert decision_band(580) == "APPROVE"
    assert decision_band(530) == "REVIEW"
    assert decision_band(400) == "DECLINE"
