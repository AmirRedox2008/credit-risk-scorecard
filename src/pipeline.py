"""End-to-end scorecard pipeline: raw features -> score.

Holds the fitted WOE binner, the selected feature list and the logistic
scorecard, and exposes ``predict_proba`` / ``score`` on *raw* application
rows. This single object is what gets serialized for the API and the
dashboard, so training and serving cannot drift apart.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .binning import WOEBinner
from .scorecard import Scorecard
from .selection import select_features

__all__ = ["CreditScorecardPipeline"]


class CreditScorecardPipeline:
    """Fits and serves the WOE + logistic-regression scorecard."""

    def __init__(
        self,
        binner_kwargs: dict | None = None,
        scorecard_kwargs: dict | None = None,
        min_iv: float = 0.02,
        max_corr: float = 0.70,
    ):
        self.binner_kwargs = binner_kwargs or {}
        self.scorecard_kwargs = scorecard_kwargs or {}
        self.min_iv = min_iv
        self.max_corr = max_corr

        self.binner_: WOEBinner | None = None
        self.scorecard_: Scorecard | None = None
        self.selected_features_: list[str] = []
        self.columns_used_: list[str] = []

    # ------------------------------------------------------------------ fit
    def fit(self, X_raw: pd.DataFrame, y) -> "CreditScorecardPipeline":
        self.columns_used_ = list(X_raw.columns)
        self.binner_ = WOEBinner(**self.binner_kwargs)
        self.binner_.fit(X_raw, y)

        Xw = self.binner_.transform(X_raw)
        self.selected_features_ = select_features(
            Xw, y, self.binner_, min_iv=self.min_iv, max_corr=self.max_corr
        )
        self.scorecard_ = Scorecard(**self.scorecard_kwargs)
        self.scorecard_.fit(Xw[self.selected_features_], y)
        return self

    # -------------------------------------------------------------- serving
    def _woe_frame(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        Xw = self.binner_.transform(X_raw)
        return Xw[self.selected_features_]

    def predict_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Probability of default (BAD) for raw application rows."""
        return self.scorecard_.predict_proba(self._woe_frame(X_raw))

    def score(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Integer scorecard points for raw application rows."""
        return self.scorecard_.score(self._woe_frame(X_raw))

    # ----------------------------------------------------------- artifacts
    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "CreditScorecardPipeline":
        return joblib.load(path)
