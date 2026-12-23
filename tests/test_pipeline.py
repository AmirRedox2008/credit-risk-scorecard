"""End-to-end pipeline test with save/load roundtrip."""

import numpy as np

from src.pipeline import CreditScorecardPipeline


def test_pipeline_fit_score_roundtrip(synthetic_credit, tmp_path):
    X = synthetic_credit.drop(columns=["TARGET"])
    y = synthetic_credit["TARGET"]

    pipe = CreditScorecardPipeline(
        binner_kwargs={"max_bins": 6},
        scorecard_kwargs={"pdo": 20, "base_score": 600, "base_odds_good": 19.0},
        min_iv=0.02,
        max_corr=0.8,
    )
    pipe.fit(X, y)
    scores = pipe.score(X)
    probs = pipe.predict_proba(X)

    assert scores.min() > 0
    assert ((probs > 0) & (probs < 1)).all()
    assert pipe.scorecard_.model_summary_ is not None

    path = tmp_path / "pipe.pkl"
    pipe.save(path)
    loaded = CreditScorecardPipeline.load(path)
    assert np.array_equal(loaded.score(X), scores)
