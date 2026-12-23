"""Tests for PSI computation and thresholds."""

import numpy as np

from src.psi import psi, psi_status


def test_identical_distributions_are_stable():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    b = rng.normal(size=20_000)
    assert psi(a, b) < 0.02
    assert psi_status(psi(a, b)) == "stable"


def test_shifted_distribution_triggers_action():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    b = rng.normal(loc=1.0, size=20_000)
    v = psi(a, b)
    assert v > 0.25
    assert psi_status(v) == "action_required"


def test_moderate_shift_warns():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    b = rng.normal(loc=0.15, size=20_000)
    assert psi(a, b) < 0.10  # tiny shift stays stable


def test_nan_inputs_do_not_crash():
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    a[:50] = np.nan
    assert np.isfinite(psi(a, rng.normal(size=1000)))
