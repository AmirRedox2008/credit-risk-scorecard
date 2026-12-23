"""XGBoost challenger model and champion/challenger comparison.

A production scorecard always has a challenger: a more flexible model
that is monitored against the champion. Here XGBoost plays that role -
it usually buys a couple of AUC points at the cost of explainability,
so the trade-off is reported explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import classification_metrics

__all__ = ["ChallengerModel", "prepare_matrix", "compare_models"]

DEFAULT_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "eval_metric": "auc",
}


def prepare_matrix(train_df: pd.DataFrame, *others: pd.DataFrame,
                   target: str = "TARGET", id_col: str = "SK_ID_CURR"):
    """One-hot encode train (+ any holdout frames) consistently.

    Returns ``(X_train, y_train, [X_other, ...], columns)``. Holdout frames
    are reindexed on the training dummy columns so train and OOT always
    share the same design matrix.
    """
    cols_to_drop = [c for c in (target, id_col) if c in train_df.columns]
    X_train = pd.get_dummies(
        train_df.drop(columns=cols_to_drop), dummy_na=True
    )
    y_train = train_df[target].astype(int) if target in train_df.columns else None
    other_mats = []
    for df in others:
        X_other = pd.get_dummies(df.drop(columns=cols_to_drop), dummy_na=True)
        X_other = X_other.reindex(columns=X_train.columns, fill_value=0)
        other_mats.append(X_other)
    return X_train, y_train, other_mats, list(X_train.columns)


class ChallengerModel:
    """XGBoost wrapper with class weighting and early stopping."""

    def __init__(self, params: dict | None = None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.model_ = None
        self.best_iteration_ = None

    def fit(self, X: pd.DataFrame, y, valid_size: float = 0.15,
            early_stopping_rounds: int = 50, seed: int = 42):
        from xgboost import XGBClassifier
        from sklearn.model_selection import train_test_split

        y = pd.Series(y).astype(int)
        spw = float((y == 0).sum() / max((y == 1).sum(), 1))
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=valid_size, stratify=y, random_state=seed
        )
        self.model_ = XGBClassifier(
            scale_pos_weight=spw,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=early_stopping_rounds,
            **{k: v for k, v in self.params.items() if k != "eval_metric"},
        )
        self.model_.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        try:
            self.best_iteration_ = int(self.model_.best_iteration)
        except AttributeError:
            self.best_iteration_ = None
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of BAD (class 1)."""
        return self.model_.predict_proba(X)[:, 1]

    def feature_importance(self, columns: list[str], top: int = 20) -> pd.DataFrame:
        imp = getattr(self.model_, "feature_importances_", None)
        if imp is None:
            return pd.DataFrame()
        df = pd.DataFrame({"feature": columns, "importance": imp})
        return df.sort_values("importance", ascending=False).head(top).reset_index(drop=True)


def compare_models(y_true, probas: dict, id_col: str | None = None) -> pd.DataFrame:
    """Champion vs challenger metrics table.

    ``probas`` maps a model label to predicted probability of BAD.
    """
    rows = [classification_metrics(y_true, p, name) for name, p in probas.items()]
    df = pd.DataFrame(rows).set_index("model").round(4)
    df["delta_auc"] = df["auc"] - df.loc[df.index[0], "auc"] if len(df) > 1 else 0.0
    return df
