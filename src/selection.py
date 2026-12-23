"""Feature selection on the WOE-transformed design matrix.

Classic scorecard recipe: keep features with enough information value,
then break multicollinearity with a greedy correlation filter that always
keeps the stronger (higher-IV) member of a correlated pair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["select_features"]


def select_features(
    Xw: pd.DataFrame,
    y,
    binner,
    min_iv: float = 0.02,
    max_corr: float = 0.70,
) -> list[str]:
    """Return the ordered list of feature names kept for the scorecard.

    Parameters
    ----------
    Xw:
        WOE-transformed features (output of ``WOEBinner.transform``).
    y:
        Binary target (1 = bad).
    binner:
        Fitted ``WOEBinner`` (used for the per-feature IV).
    min_iv:
        Minimum information value for a feature to be considered.
    max_corr:
        Maximum absolute Spearman correlation tolerated between two kept
        features.
    """
    ivs = binner.iv_
    ranked = sorted(
        [c for c in Xw.columns if ivs.get(c, 0.0) >= min_iv],
        key=lambda c: -ivs[c],
    )
    if not ranked:
        raise ValueError(
            "No feature passes min_iv=%.3f - check the target alignment "
            "(y=1 must be the bad/default class)." % min_iv
        )

    corr = Xw[ranked].corr(method="spearman").abs().to_numpy()
    kept: list[str] = []
    for i, feat in enumerate(ranked):
        if all(corr[i, ranked.index(k)] < max_corr for k in kept):
            kept.append(feat)
    return kept
