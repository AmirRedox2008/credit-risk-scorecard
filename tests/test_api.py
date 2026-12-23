"""FastAPI service tests using a tiny pipeline trained on synthetic data."""

import numpy as np
import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
TestClient = pytest.importorskip("fastapi.testclient").TestClient

from api.main import _score_one, app  # noqa: E402
from src.pipeline import CreditScorecardPipeline  # noqa: E402


@pytest.fixture(scope="module")
def client(synthetic_credit, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("models")
    X = synthetic_credit.drop(columns=["TARGET"])
    pipe = CreditScorecardPipeline(
        binner_kwargs={"max_bins": 5},
        scorecard_kwargs={"pdo": 20, "base_score": 600, "base_odds_good": 19.0},
    )
    pipe.fit(X, synthetic_credit["TARGET"])
    pipe.save(tmp / "scorecard_pipeline.pkl")

    import api.main as api_main
    api_main.MODEL_PATH = tmp / "scorecard_pipeline.pkl"
    with TestClient(app) as c:  # lifespan loads the patched model path
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score_endpoint(client, synthetic_credit):
    row = synthetic_credit.drop(columns=["TARGET"]).iloc[0].to_dict()
    r = client.post("/score", json={"features": row})
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["score"] < 2000
    assert body["decision"] in {"APPROVE", "REVIEW", "DECLINE"}


def test_score_with_partial_features(client):
    r = client.post("/score", json={"features": {"AGE": 35}})
    assert r.status_code == 200  # missing columns -> Missing bin fallback


def test_batch_endpoint(client, synthetic_credit):
    rows = synthetic_credit.drop(columns=["TARGET"]).head(5).to_dict("records")
    r = client.post("/score-batch", json={"records": rows})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 5


def test_scores_are_deterministic(client, synthetic_credit):
    row = synthetic_credit.drop(columns=["TARGET"]).iloc[3].to_dict()
    a = client.post("/score", json={"features": row}).json()
    b = client.post("/score", json={"features": row}).json()
    assert a == b
