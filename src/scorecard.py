"""Logistic-regression scorecard with industry-standard point scaling.

The champion model of this project: a logistic regression fitted on
WOE-transformed features.

Scaling (Siddiqi convention)
----------------------------
``Score = Offset - Factor * ln(odds_bad)``

* ``Factor = PDO / ln(2)``  (points that double the odds)
* ``Offset = base_score - Factor * ln(base_odds_good)``

With the defaults (PDO=20, base_score=600, odds of GOOD:BAD = 19:1 at 600),
a borrower whose odds double gains 20 points. The intercept is spread
evenly across the features, so every feature gets its own
points-per-bin table (see ``points_table``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except ImportError:  # pragma: no cover
    HAS_STATSMODELS = False
    from sklearn.linear_model import LogisticRegression

__all__ = ["Scorecard", "decision_band"]


def decision_band(score: float, approve_min: float = 560, review_min: float = 500) -> str:
    """Map a scorecard score to a business decision."""
    if score >= approve_min:
        return "APPROVE"
    if score >= review_min:
        return "REVIEW"
    return "DECLINE"


class Scorecard:
    """WOE-based logistic regression scorecard.

    Parameters
    ----------
    pdo:
        Points to double the odds.
    base_score:
        Score anchoring ``base_odds_good``.
    base_odds_good:
        Odds of GOOD : BAD at ``base_score`` (19 means 19 goods per bad).
    min_pvalue:
        Features with a Wald p-value above this are dropped iteratively.
    enforce_negative:
        Require every feature coefficient to be negative. Because WOE
        rises as a bin gets safer, a *positive* coefficient predicting
        P(bad) contradicts the univariate trend and is a classic sign of
        multicollinearity - such features are dropped iteratively.
    """

    def __init__(
        self,
        pdo: float = 20.0,
        base_score: float = 600.0,
        base_odds_good: float = 19.0,
        min_pvalue: float = 0.05,
        enforce_negative: bool = True,
        max_drops: int = 30,
    ):
        self.pdo = pdo
        self.base_score = base_score
        self.base_odds_good = base_odds_good
        self.min_pvalue = min_pvalue
        self.enforce_negative = enforce_negative
        self.max_drops = max_drops

        self.kept_features_: list[str] = []
        self.coefficients_: dict[str, float] = {}
        self.intercept_: float = 0.0
        self.factor_: float | None = None
        self.offset_: float | None = None
        self.base_points_: float | None = None
        self.model_summary_: pd.DataFrame | None = None
        self.dropped_: list[tuple[str, str]] = []
        self.model_ = None

    # ------------------------------------------------------------------ fit
    def fit(self, Xw: pd.DataFrame, y) -> "Scorecard":
        X = Xw.reset_index(drop=True).astype(float)
        y = pd.Series(y).reset_index(drop=True).astype(int)

        feats = list(X.columns)
        dropped: list[tuple[str, str]] = []
        model = None
        for _ in range(self.max_drops):
            if not feats:
                raise RuntimeError("All features were dropped during refinement.")
            model = self._fit_model(X[feats], y)
            coefs = model.params.drop("const") if HAS_STATSMODELS else pd.Series(
                model.coef_[0], index=feats
            )
            pvals = (
                model.pvalues.drop("const")
                if HAS_STATSMODELS
                else pd.Series(1.0, index=feats)
            )
            wrong_sign = coefs[coefs > 1e-8].index.tolist() if self.enforce_negative else []
            high_p = pvals[pvals > self.min_pvalue].index.tolist()
            if wrong_sign:
                worst = coefs[wrong_sign].abs().idxmax()
                dropped.append((worst, "sign"))
                feats.remove(worst)
            elif high_p:
                worst = pvals[high_p].idxmax()
                dropped.append((worst, "pvalue"))
                feats.remove(worst)
            else:
                break

        self.model_ = model
        self.kept_features_ = feats
        self.dropped_ = dropped
        self.intercept_ = float(model.params["const"]) if HAS_STATSMODELS else float(model.intercept_[0])
        self.coefficients_ = {
            f: float(model.params[f]) if HAS_STATSMODELS else float(model.coef_[0][feats.index(f)])
            for f in feats
        }

        summary = pd.DataFrame({
            "feature": feats,
            "coefficient": [self.coefficients_[f] for f in feats],
        })
        if HAS_STATSMODELS:
            summary["p_value"] = [float(model.pvalues[f]) for f in feats]
        self.model_summary_ = summary

        # ---- scaling
        self.factor_ = self.pdo / np.log(2.0)
        self.offset_ = self.base_score - self.factor_ * np.log(self.base_odds_good)
        n = max(len(feats), 1)
        self.base_points_ = (self.offset_ - self.factor_ * self.intercept_) / n
        return self

    def _fit_model(self, X: pd.DataFrame, y: pd.Series):
        if HAS_STATSMODELS:
            Xc = sm.add_constant(X, has_constant="add")
            return sm.Logit(y, Xc).fit(disp=0, maxiter=200)
        return LogisticRegression(max_iter=2000, solver="lbfgs").fit(X, y)

    # ------------------------------------------------------------- scoring
    def _log_odds(self, Xw: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.kept_features_ if f not in Xw.columns]
        if missing:
            raise KeyError(f"Missing WOE columns for scoring: {missing}")
        z = np.full(len(Xw), self.intercept_, dtype=float)
        for f, c in self.coefficients_.items():
            z += c * Xw[f].to_numpy(dtype=float)
        return z

    def predict_proba(self, Xw: pd.DataFrame) -> np.ndarray:
        """Probability of BAD (default)."""
        z = self._log_odds(Xw)
        return 1.0 / (1.0 + np.exp(-z))

    def score(self, Xw: pd.DataFrame) -> np.ndarray:
        """Continuous scorecard score (rounded to integers)."""
        raw = self.offset_ - self.factor_ * self._log_odds(Xw)
        return np.round(raw).astype(int)

    def score_points_continuous(self, Xw: pd.DataFrame) -> np.ndarray:
        """Unrounded score - useful for tests and calibration checks."""
        return self.offset_ - self.factor_ * self._log_odds(Xw)

    # -------------------------------------------------------- points table
    def points_table(self, binner) -> pd.DataFrame:
        """Per-feature, per-bin point allocation of the scorecard.

        ``total_score = sum over features of points(bin)`` (plus the base
        intercept points, spread evenly across features).
        """
        rows = []
        for feat in self.kept_features_:
            coef = self.coefficients_[feat]
            woe = binner.woe_[feat]
            table = binner.tables_[feat].reset_index(drop=True)
            for b in range(min(len(woe), len(table))):
                pts = self.base_points_ - self.factor_ * coef * woe[b]
                rows.append({
                    "feature": feat,
                    "bin": table.loc[b, "bin"],
                    "woe": woe[b],
                    "count_pct": table.loc[b, "count_pct"],
                    "bad_rate": table.loc[b, "bad_rate"],
                    "points": int(round(pts)),
                })
        return pd.DataFrame(rows)
