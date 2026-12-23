"""FastAPI scoring service for the credit risk scorecard.

Serves the trained ``scorecard_pipeline.pkl`` artifact:

    uvicorn api.main:app --reload --port 8000

    GET  /health
    POST /score         {"features": {...one application row...}}
    POST /score-batch   {"records": [{...}, {...}]}

Partial payloads are accepted: missing training columns fall back to the
binner's Missing bin, exactly like real applications with empty fields.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import CreditScorecardPipeline  # noqa: E402
from src.scorecard import decision_band  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "scorecard_pipeline.pkl"

_state: Dict[str, Any] = {"pipeline": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        _state["pipeline"] = CreditScorecardPipeline.load(MODEL_PATH)
    yield
    _state["pipeline"] = None


app = FastAPI(
    title="Credit Risk Scorecard API",
    description="Score credit applications with a WOE/logistic-regression scorecard.",
    version="1.0.0",
    lifespan=lifespan,
)


class ScoreRequest(BaseModel):
    features: Dict[str, Any]


class BatchRequest(BaseModel):
    records: List[Dict[str, Any]]


def _score_one(pipe: CreditScorecardPipeline, features: Dict[str, Any]) -> dict:
    row = pd.DataFrame([features])
    score = int(pipe.score(row)[0])
    p_bad = float(pipe.predict_proba(row)[0])
    return {
        "score": score,
        "probability_default": round(p_bad, 4),
        "decision": decision_band(score),
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state["pipeline"] is not None,
            "model_path": str(MODEL_PATH)}


@app.post("/score")
def score(req: ScoreRequest):
    pipe = _state["pipeline"]
    if pipe is None:
        raise HTTPException(503, "Model not loaded - run scripts/run_pipeline.py first.")
    try:
        return _score_one(pipe, req.features)
    except Exception as exc:  # keep API errors readable
        raise HTTPException(422, f"Scoring failed: {exc}")


@app.post("/score-batch")
def score_batch(req: BatchRequest):
    pipe = _state["pipeline"]
    if pipe is None:
        raise HTTPException(503, "Model not loaded - run scripts/run_pipeline.py first.")
    if not req.records:
        raise HTTPException(422, "records must not be empty")
    try:
        df = pd.DataFrame(req.records)
        scores = pipe.score(df)
        probs = pipe.predict_proba(df)
        return {
            "results": [
                {
                    "score": int(s),
                    "probability_default": round(float(p), 4),
                    "decision": decision_band(int(s)),
                }
                for s, p in zip(scores, probs)
            ]
        }
    except Exception as exc:
        raise HTTPException(422, f"Batch scoring failed: {exc}")
