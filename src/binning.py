"""Weight-of-Evidence / Information-Value binning.

Convention used throughout this project (standard credit-risk convention):

* ``y = 1`` -> BAD  (loan defaulted)
* ``y = 0`` -> GOOD (loan repaid)
* ``WOE_i = ln( %goods_i / %bads_i )``  -> higher WOE means a safer bin
* ``IV    = sum_i ( %good_i - %bad_i ) * WOE_i``

Design decisions
----------------
* Numeric features are cut into quantile bins, then adjacent bins are merged
  until every bin holds at least ``min_bin_rate`` of the population and the
  WOE trend is **monotonic** - the standard constraint for a
  regulator-friendly scorecard.
* Categorical attributes are first ordered by observed bad rate and then
  merged with the same rules, so every categorical feature becomes a
  monotone risk-ordered grouping.
* Missing values are never dropped and never imputed: they get their own
  ``Missing`` bin with its own WOE. In credit data missingness is
  informative, and this keeps scoring well-defined at inference time.
* Empty bins are smoothed with the classic +0.5 Laplace-style correction
  (same recipe as the ``scorecardpy`` package) so WOE never explodes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

__all__ = ["WOEBinner"]

MISSING_LABEL = "Missing"


def _smooth_woe_iv(good: np.ndarray, bad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin WOE and IV with +0.5 smoothing (scorecardpy recipe)."""
    n_bins = len(good)
    dist_good = (good + 0.5) / (good.sum() + 0.5 * n_bins)
    dist_bad = (bad + 0.5) / (bad.sum() + 0.5 * n_bins)
    woe = np.log(dist_good / dist_bad)
    iv = (dist_good - dist_bad) * woe
    return woe, iv


def _is_monotonic(seq: np.ndarray, tol: float = 1e-9) -> bool:
    d = np.diff(seq)
    return bool((d >= -tol).all() or (d <= tol).all())


class WOEBinner:
    """Fit monotonic WOE/IV bins for numeric and categorical features.

    Parameters
    ----------
    max_bins:
        Upper bound on the number of regular bins per feature.
    min_bin_rate:
        Minimum population share every bin must hold.
    monotonic:
        Enforce a monotone WOE trend across ordered bins.
    """

    def __init__(
        self,
        max_bins: int = 10,
        min_bin_rate: float = 0.05,
        monotonic: bool = True,
        max_categories: int = 100,
    ):
        self.max_bins = max_bins
        self.min_bin_rate = min_bin_rate
        self.monotonic = monotonic
        self.max_categories = max_categories

        # fitted state
        self.bin_edges_: dict[str, np.ndarray] = {}
        self.cat_groups_: dict[str, dict] = {}
        self.n_bins_: dict[str, int] = {}
        self.woe_: dict[str, np.ndarray] = {}      # k regular bins + 1 missing bin
        self.iv_: dict[str, float] = {}
        self.tables_: dict[str, pd.DataFrame] = {}
        self.fallback_bin_: dict[str, int] = {}    # unseen category -> this bin
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y) -> "WOEBinner":
        y = pd.Series(y).reset_index(drop=True).astype(int)
        X = X.reset_index(drop=True)
        for col in X.columns:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                self._fit_numeric(col, s, y)
            else:
                self._fit_categorical(col, s, y)
        self.feature_names_ = list(self.tables_.keys())
        return self

    # ------------------------------------------------------- numeric path
    def _fit_numeric(self, col: str, s: pd.Series, y: pd.Series) -> None:
        x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(x)
        if valid.sum() < 2 or np.unique(x[valid]).size < 2:
            return
        xv, yv = x[valid], y.to_numpy()[valid]

        edges = self._initial_edges(xv, yv)
        if edges.size == 0:
            return
        edges = self._merge_loop(xv, yv, edges)
        k = edges.size + 1

        # final bins on the full column (missing -> its own bin)
        bin_idx = np.full(len(x), -1, dtype=int)
        bin_idx[valid] = np.searchsorted(edges, xv, side="right")
        self._finalize(col, bin_idx, y, k, kind="numeric", edges=edges)

    def _initial_edges(self, xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
        qs = np.quantile(xv, np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1])
        edges = np.unique(qs)
        if edges.size < 2:
            # quantiles collapsed (discrete/heavy-tailed column): try a tree
            min_leaf = max(20, int(self.min_bin_rate * len(xv)))
            try:
                tree = DecisionTreeClassifier(
                    max_leaf_nodes=self.max_bins,
                    min_samples_leaf=min_leaf,
                    random_state=42,
                )
                tree.fit(xv.reshape(-1, 1), yv)
                thr = tree.tree_.threshold[tree.tree_.feature >= 0]
                edges = np.unique(thr)
            except Exception:
                edges = edges
        if edges.size == 0:
            edges = np.unique([np.quantile(xv, 0.5)])
        return edges

    def _merge_loop(self, xv: np.ndarray, yv: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Merge adjacent bins until min-rate and monotonicity hold."""
        edges = edges.astype(float)
        for _ in range(200):
            k = edges.size + 1
            if k <= 1:
                break
            bin_idx = np.searchsorted(edges, xv, side="right")
            good, bad = self._counts(bin_idx, yv, k)
            n = good + bad
            woe, _ = _smooth_woe_iv(good, bad)
            rate = n / n.sum()

            small = rate < self.min_bin_rate
            if small.any():
                b = int(np.argmin(np.where(small, rate, np.inf)))
                if b == 0:
                    e = 0
                elif b == k - 1:
                    e = k - 2
                else:
                    e = b - 1 if abs(woe[b] - woe[b - 1]) <= abs(woe[b + 1] - woe[b]) else b
                edges = np.delete(edges, e)
                continue

            if self.monotonic and k > 2 and not _is_monotonic(woe):
                d = np.abs(np.diff(woe))
                edges = np.delete(edges, int(np.argmin(d)))
                continue
            break
        return edges

    @staticmethod
    def _counts(bin_idx: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        n = np.bincount(bin_idx, minlength=k).astype(float)
        bad = np.bincount(bin_idx, weights=y, minlength=k)
        return n - bad, bad

    # --------------------------------------------------- categorical path
    def _fit_categorical(self, col: str, s: pd.Series, y: pd.Series) -> None:
        vals = s.astype(object)
        vals = vals.where(vals.notna(), "__MISSING__")

        # cap cardinality: rare tail categories collapse into __OTHER__
        counts = vals.value_counts()
        if len(counts) > self.max_categories:
            keep = set(counts.index[: self.max_categories - 1])
            vals = vals.where(vals.isin(keep), "__OTHER__")

        if vals.nunique() < 2:
            return

        # order categories by observed bad rate (low risk -> high risk)
        tmp = pd.DataFrame({"c": vals.to_numpy(), "y": y.to_numpy()})
        order = tmp.groupby("c")["y"].mean().sort_values().index.to_numpy()
        code_map = {c: i for i, c in enumerate(order)}
        codes = vals.map(code_map).to_numpy(dtype=float)

        # initial edges between every pair of adjacent categories
        edges = np.arange(0.5, len(order) - 1, 1.0)
        edges = self._merge_loop(codes, y.to_numpy(), edges)
        k = edges.size + 1

        # rebuild {category: bin} from the final edges
        bin_by_code = np.searchsorted(edges, np.arange(len(order)), side="right")
        cat_groups = {order[i]: int(bin_by_code[i]) for i in range(len(order))}

        bin_idx = codes.round().astype(int).reshape(-1)
        bin_idx = np.clip(bin_idx, 0, k - 1)
        self._finalize(col, bin_idx, y, k, kind="categorical",
                       cat_groups=cat_groups, raw_vals=vals.to_numpy())

    # -------------------------------------------------------------- shared
    def _finalize(self, col, bin_idx, y, k, kind="numeric", edges=None,
                  cat_groups=None, raw_vals=None) -> None:
        y = y.to_numpy()
        idx_ext = np.where(bin_idx < 0, k, bin_idx)  # -1 (missing) -> slot k
        good, bad = self._counts(idx_ext, y, k + 1)
        woe, iv = _smooth_woe_iv(good, bad)

        self.n_bins_[col] = k
        self.woe_[col] = woe
        self.iv_[col] = float(iv.sum())
        if kind == "numeric":
            self.bin_edges_[col] = edges
        else:
            self.cat_groups_[col] = cat_groups
            sizes = np.bincount(np.clip(bin_idx, 0, k - 1), minlength=k)
            self.fallback_bin_[col] = int(np.argmax(sizes))

        # tidy summary table (bins in order, missing last)
        rows = []
        for b in range(k + 1):
            is_missing = b == k
            if is_missing and good[b] + bad[b] == 0:
                continue
            label = MISSING_LABEL if b == k else self._bin_label(col, b, kind, edges, cat_groups)
            n = good[b] + bad[b]
            rows.append({
                "bin": label,
                "count": int(n),
                "count_pct": n / len(y),
                "goods": int(good[b]),
                "bads": int(bad[b]),
                "bad_rate": bad[b] / n if n else np.nan,
                "woe": woe[b],
                "iv": iv[b],
            })
        self.tables_[col] = pd.DataFrame(rows)

    def _bin_label(self, col, b, kind, edges, cat_groups) -> str:
        if kind == "numeric":
            lo = edges[b - 1] if b > 0 else -np.inf
            hi = edges[b] if b < len(edges) else np.inf
            lo_s = "-inf" if lo == -np.inf else f"{lo:.4g}"
            hi_s = "inf" if hi == np.inf else f"{hi:.4g}"
            return f"({lo_s}, {hi_s}]"
        # categorical: list the categories grouped into bin b
        cats = [c for c, bin_id in sorted(cat_groups.items(), key=lambda kv: kv[1])
                if bin_id == b]
        shown = cats[:6]
        text = ", ".join(str(c) for c in shown)
        if len(cats) > 6:
            text += f", +{len(cats) - 6} more"
        return text or MISSING_LABEL

    # ---------------------------------------------------------- transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the WOE-transformed frame (one column per fitted feature).

        Tolerant at inference time: input columns that were not part of
        training are ignored, and training columns that are absent are
        scored through their ``Missing`` bin - so a partially-filled API
        payload still produces a score.
        """
        out = pd.DataFrame(index=X.index)
        for col in self.feature_names_:
            if col in X.columns:
                out[col] = self._transform_col(X[col], col)
            else:
                woe = self.woe_[col]
                out[col] = woe[self.n_bins_[col]]  # missing-bin WOE
        return out

    def _transform_col(self, s: pd.Series, col: str) -> pd.Series:
        woe = self.woe_[col]
        k = self.n_bins_[col]
        if col in self.bin_edges_:
            x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            idx = np.full(len(x), -1, dtype=int)
            m = ~np.isnan(x)
            idx[m] = np.searchsorted(self.bin_edges_[col], x[m], side="right")
            idx = np.where(idx < 0, k, idx)
            return pd.Series(woe[idx], index=s.index)
        # categorical
        vals = s.astype(object)
        vals = vals.where(vals.notna(), "__MISSING__")
        groups = self.cat_groups_[col]
        mapped = vals.map(groups)
        # unseen categories -> most populated training bin
        mapped = mapped.fillna(self.fallback_bin_[col])
        return pd.Series(woe[mapped.to_numpy(dtype=int)], index=s.index)

    # ------------------------------------------------------------- helpers
    def iv_ranking(self) -> pd.DataFrame:
        """All fitted features sorted by information value."""
        df = pd.DataFrame({
            "feature": list(self.iv_.keys()),
            "iv": list(self.iv_.values()),
        }).sort_values("iv", ascending=False).reset_index(drop=True)
        df["predictive_power"] = pd.cut(
            df["iv"],
            bins=[-np.inf, 0.02, 0.1, 0.3, np.inf],
            labels=["useless", "weak", "medium", "strong"],
        )
        return df

    def woe_plot_data(self, col: str) -> pd.DataFrame:
        """Convenience accessor for plotting the WOE trend of one feature."""
        return self.tables_[col][["bin", "woe", "bad_rate", "count_pct"]]
