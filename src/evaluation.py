"""Model evaluation: KS statistic, Gini, lift table and plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

__all__ = [
    "ks_statistic",
    "gini_coefficient",
    "classification_metrics",
    "lift_table",
    "plot_roc",
    "plot_ks",
    "plot_score_distribution",
    "plot_iv_ranking",
    "plot_woe_trend",
]


def ks_statistic(y_true, p_bad) -> tuple[float, float]:
    """Kolmogorov-Smirnov statistic and the threshold where it occurs."""
    fpr, tpr, thr = roc_curve(y_true, p_bad)
    ks_values = tpr - fpr
    i = int(np.argmax(ks_values))
    return float(ks_values[i]), float(thr[i])


def gini_coefficient(y_true, p_bad) -> float:
    """Gini = 2 * AUC - 1."""
    return 2.0 * roc_auc_score(y_true, p_bad) - 1.0


def classification_metrics(y_true, p_bad, model_name: str = "model") -> dict:
    ks, ks_thr = ks_statistic(y_true, p_bad)
    return {
        "model": model_name,
        "auc": roc_auc_score(y_true, p_bad),
        "gini": 2.0 * roc_auc_score(y_true, p_bad) - 1.0,
        "ks": ks,
        "ks_threshold": ks_thr,
    }


def lift_table(y_true, p_bad, n_buckets: int = 10) -> pd.DataFrame:
    """Decile lift table ordered from riskiest to safest."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p_bad)})
    df["bucket"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_buckets,
                           labels=False) + 1
    agg = df.groupby("bucket")["y"].agg(["count", "sum"]).rename(
        columns={"count": "n", "sum": "bads"}
    )
    agg["bad_rate"] = agg["bads"] / agg["n"]
    agg["bads_cum_share"] = agg["bads"].cumsum() / agg["bads"].sum()
    agg["lift"] = agg["bad_rate"] / df["y"].mean()
    return agg.reset_index()


# ------------------------------------------------------------------ plots
def plot_roc(y_true, curves: dict, path=None, title: str = "ROC curves"):
    """``curves`` maps a label to predicted probabilities of BAD."""
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for label, p in curves.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        auc = roc_auc_score(y_true, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_ks(y_true, p_bad, path=None, title: str = "KS statistic"):
    fpr, tpr, _ = roc_curve(y_true, p_bad)
    ks = tpr - fpr
    i = int(np.argmax(ks))
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    x = np.linspace(0, 1, len(tpr))
    ax.plot(x, tpr, label="Cumulative bads (TPR)")
    ax.plot(x, fpr, label="Cumulative goods (FPR)")
    ax.vlines(x[i], fpr[i], tpr[i], color="red", linestyle="--",
              label=f"KS={ks[i]:.3f}")
    ax.set_xlabel("Population share (sorted by risk)")
    ax.set_ylabel("Cumulative rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_score_distribution(scores_good, scores_bad, path=None,
                            title: str = "Score distribution"):
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    bins = np.histogram_bin_edges(np.concatenate([scores_good, scores_bad]), bins=40)
    ax.hist(scores_good, bins=bins, alpha=0.6, density=True, label="Goods", color="#2e7d32")
    ax.hist(scores_bad, bins=bins, alpha=0.6, density=True, label="Bads", color="#c62828")
    ax.set_xlabel("Scorecard score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_iv_ranking(iv_df: pd.DataFrame, top: int = 20, path=None,
                    title: str = "Information value ranking"):
    top_df = iv_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.32 * len(top_df))), constrained_layout=True)
    ax.barh(top_df["feature"], top_df["iv"], color="#1565c0")
    for x in (0.02, 0.1, 0.3):
        ax.axvline(x, color="grey", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Information value")
    ax.set_title(title)
    if path:
        fig.savefig(path, dpi=150, bbox_inches=None)
        plt.close(fig)
    return fig


def plot_woe_trend(binner, cols, n_cols: int = 3, path=None,
                   title: str = "WOE trends"):
    """Small multiples of the WOE trend for the given features."""
    n = len(cols)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 2.8 * n_rows),
                             constrained_layout=True, squeeze=False)
    for i, col in enumerate(cols):
        ax = axes[i // n_cols][i % n_cols]
        tbl = binner.tables_[col]
        ax.plot(range(len(tbl)), tbl["woe"], marker="o", markersize=4)
        ax.set_xticks(range(len(tbl)))
        ax.set_xticklabels(tbl["bin"], rotation=45, ha="right", fontsize=6)
        ax.set_title(col, fontsize=9)
        ax.axhline(0, color="grey", linewidth=0.6, linestyle=":")
    for j in range(n, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")
    fig.suptitle(title)
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
