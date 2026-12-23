"""Smoke test the entire pipeline on synthetic credit-like data.

Runs the full stack (binning -> selection -> scorecard -> challenger ->
PSI -> artifact roundtrip) WITHOUT the Kaggle dataset, so you can verify
the installation in a couple of minutes:

    python scripts/smoke_test.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import CreditScorecardPipeline  # noqa: E402
from src.challenger import ChallengerModel  # noqa: E402
from src.psi import psi, psi_status  # noqa: E402


def make_synthetic_credit(n: int = 15000, seed: int = 42) -> pd.DataFrame:
    """Home-Credit-flavoured synthetic data: 1 = bad, ~8% bad rate."""
    X, y = make_classification(
        n_samples=n, n_features=6, n_informative=5, n_redundant=1,
        weights=[0.92, 0.08], flip_y=0.02, random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "AMT_INCOME_TOTAL": np.round(np.exp(X[:, 0] * 0.4) * 50_000 + 30_000),
        "AMT_CREDIT": np.round(np.exp(X[:, 1] * 0.5) * 100_000 + 50_000),
        "AGE": np.clip(65 - X[:, 2] * 8, 18, 74),
        "DAYS_EMPLOYED": np.round(np.clip(2000 - X[:, 3] * 400, 0, 15_000)),
        "EXT_SCORE_1": np.clip(0.72 - X[:, 4] * 0.05, 0.05, 0.95),
        "CNT_CHILDREN": np.clip(rng.integers(0, 4, n) - (X[:, 5] > 1), 0, 5),
        "OCCUPATION_TYPE": rng.choice(
            ["Laborers", "Sales", "Core staff", "Managers", "Drivers"], n
        ),
        "CODE_GENDER": rng.choice(["M", "F"], n),
        "TARGET": y,
    })
    # inject informative missingness (like real credit data)
    df.loc[rng.random(n) < 0.07, "EXT_SCORE_1"] = np.nan
    df.loc[rng.random(n) < 0.05, "OCCUPATION_TYPE"] = np.nan
    return df


def main() -> int:
    df = make_synthetic_credit()
    print(f"Synthetic data: {df.shape[0]:,} rows, bad rate {df['TARGET'].mean():.2%}")

    pipe = CreditScorecardPipeline(
        binner_kwargs={"max_bins": 8, "min_bin_rate": 0.05, "monotonic": True},
        scorecard_kwargs={"pdo": 20, "base_score": 600, "base_odds_good": 19.0},
        min_iv=0.02,
        max_corr=0.8,
    )
    pipe.fit(df.drop(columns=["TARGET"]), df["TARGET"])

    print(f"Binned features: {len(pipe.binner_.feature_names_)}")
    print(f"Selected: {pipe.selected_features_}")
    print("Dropped:", pipe.scorecard_.dropped_)
    assert all(c < 0 for c in pipe.scorecard_.coefficients_.values()), \
        "all scorecard coefficients must be negative"

    scores = pipe.score(df.drop(columns=["TARGET"]))
    probs = pipe.predict_proba(df.drop(columns=["TARGET"]))
    assert scores.min() > 0 and scores.max() < 2000, "scores in a sane range"
    assert (probs >= 0).all() and (probs <= 1).all()

    # PSI: identical halves must be stable, shifted copy must not be
    half = len(df) // 2
    s1, s2 = scores[:half], scores[half:]
    print(f"PSI (same-population halves): {psi(s1, s2):.4f} -> {psi_status(psi(s1, s2))}")
    shifted = pd.Series(s2) - 60  # simulate drift / cutoff change
    p_shift = psi(s1, shifted)
    print(f"PSI (shifted population):     {p_shift:.4f} -> {psi_status(p_shift)}")
    assert p_shift > 0.25, "shifted population must trigger action_required"

    # challenger (small, just to prove the code path)
    X_ch = pd.get_dummies(df.drop(columns=["TARGET"]), dummy_na=True)
    ch = ChallengerModel({"n_estimators": 60, "max_depth": 3}).fit(X_ch, df["TARGET"])
    ch_p = ch.predict_proba(X_ch)
    assert (ch_p >= 0).all() and (ch_p <= 1).all()

    # artifact roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pipe.pkl"
        pipe.save(path)
        loaded = CreditScorecardPipeline.load(path)
        assert np.array_equal(loaded.score(df.drop(columns=["TARGET"])), scores), \
            "save/load must reproduce identical scores"

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
