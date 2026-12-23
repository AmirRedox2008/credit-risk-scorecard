"""Population Stability Index (PSI) for score and feature monitoring.

Standard industry thresholds applied by ``psi_status``:

* PSI < 0.10        -> stable, no action
* 0.10 <= PSI < 0.25-> warning, investigate
* PSI >= 0.25       -> significant shift, re-fit / re-bin recommended
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["psi", "psi_table", "psi_status", "PSI_WARNING", "PSI_ACTION"]

PSI_WARNING = 0.10
PSI_ACTION = 0.25


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between two score/feature samples.

    ``expected`` is usually the development (training) population and
    ``actual`` the live/OOT population. Bin edges come from quantiles of
    the expected sample.
    """
    e = pd.Series(expected).dropna().to_numpy(dtype=float)
    a = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(e) == 0 or len(a) == 0:
        return np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0
    e_cnt = np.histogram(np.clip(e, edges[0], edges[-1]), bins=edges)[0]
    a_cnt = np.histogram(np.clip(a, edges[0], edges[-1]), bins=edges)[0]

    n_e, n_a = e_cnt.sum(), a_cnt.sum()
    e_rate = (e_cnt + 0.5) / (n_e + 0.5 * len(e_cnt))
    a_rate = (a_cnt + 0.5) / (n_a + 0.5 * len(a_cnt))
    return float(np.sum((a_rate - e_rate) * np.log(a_rate / e_rate)))


def psi_table(expected, actual, bins: int = 10) -> pd.DataFrame:
    """Per-bin PSI breakdown (for reports and dashboards)."""
    e = pd.Series(expected).dropna().to_numpy(dtype=float)
    a = pd.Series(actual).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    e_cnt = np.histogram(np.clip(e, edges[0], edges[-1]), bins=edges)[0]
    a_cnt = np.histogram(np.clip(a, edges[0], edges[-1]), bins=edges)[0]
    n_e, n_a = e_cnt.sum(), a_cnt.sum()
    e_rate = (e_cnt + 0.5) / (n_e + 0.5 * len(e_cnt))
    a_rate = (a_cnt + 0.5) / (n_a + 0.5 * len(a_cnt))
    per_bin = (a_rate - e_rate) * np.log(a_rate / e_rate)
    labels = [f"bin {i + 1}" for i in range(len(e_cnt))]
    return pd.DataFrame({
        "bin": labels,
        "expected_pct": e_rate,
        "actual_pct": a_rate,
        "psi_component": per_bin,
    })


def psi_status(value: float) -> str:
    if np.isnan(value):
        return "unknown"
    if value < PSI_WARNING:
        return "stable"
    if value < PSI_ACTION:
        return "warning"
    return "action_required"
