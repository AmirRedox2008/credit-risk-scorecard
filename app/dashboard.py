"""Streamlit dashboard for the credit risk scorecard.

Run after ``scripts/run_pipeline.py`` has produced the model artifacts:

    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.psi import psi, psi_status  # noqa: E402
from src.scorecard import decision_band  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

st.set_page_config(page_title="Credit Risk Scorecard", page_icon=None, layout="wide")


@st.cache_resource
def load_pipeline():
    path = MODELS_DIR / "scorecard_pipeline.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_baseline_scores() -> np.ndarray | None:
    path = REPORTS_DIR / "baseline_scores.npy"
    return np.load(path) if path.exists() else None


@st.cache_data
def load_raw_sample(n: int = 2000) -> pd.DataFrame | None:
    path = RAW_DIR / "application_train.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, nrows=n)


st.title("Credit Risk Scorecard")
st.caption("WOE/IV binning - logistic regression scorecard - PSI monitoring")

pipe = load_pipeline()
if pipe is None:
    st.warning(
        "No trained model found. Run `python scripts/run_pipeline.py` first "
        "(it trains the scorecard and saves artifacts to `models/`)."
    )
    st.stop()

# --------------------------------------------------------------- data source
st.sidebar.header("Input data")
source = st.sidebar.radio("Score which population?", ("Demo sample (training data)", "Upload a CSV"))

if source == "Upload a CSV":
    upload = st.sidebar.file_uploader("Upload application rows (CSV)", type="csv")
    if upload is None:
        st.info("Upload a CSV with the same columns as application_train.csv, or switch to the demo sample.")
        st.stop()
    data = pd.read_csv(upload)
else:
    data = load_raw_sample()
    if data is None:
        st.info("Demo sample needs data/raw/application_train.csv - download it with `python scripts/download_data.py`, or upload a CSV instead.")
        st.stop()

id_col = "SK_ID_CURR" if "SK_ID_CURR" in data.columns else None
features = data.drop(columns=[c for c in (id_col, "TARGET") if c in data.columns])

# ------------------------------------------------------------------ scoring
scores = pipe.score(features)
probs = pipe.predict_proba(features)
result = pd.DataFrame({
    "SK_ID_CURR": data[id_col] if id_col else np.arange(len(data)),
    "score": scores,
    "p_default": np.round(probs, 4),
})
result["decision"] = result["score"].apply(decision_band)

c1, c2, c3 = st.columns(3)
c1.metric("Rows scored", f"{len(result):,}")
c2.metric("Average score", f"{result['score'].mean():.0f}")
c3.metric("Average P(default)", f"{result['p_default'].mean():.2%}")
st.dataframe(result.head(30), use_container_width=True)

# ------------------------------------------------------------------- charts
left, right = st.columns(2)
with left:
    st.subheader("Score distribution")
    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    ax.hist(result["score"], bins=40, color="#1565c0")
    ax.axvline(500, color="#ef6c00", linestyle="--", linewidth=1, label="review cutoff")
    ax.axvline(560, color="#2e7d32", linestyle="--", linewidth=1, label="approve cutoff")
    ax.set_xlabel("Score")
    ax.legend()
    st.pyplot(fig)

with right:
    st.subheader("Decision mix")
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    counts = result["decision"].value_counts().reindex(["APPROVE", "REVIEW", "DECLINE"]).fillna(0)
    ax2.bar(counts.index, counts.values, color=["#2e7d32", "#ef6c00", "#c62828"])
    ax2.set_ylabel("Applications")
    st.pyplot(fig2)

# --------------------------------------------------------------------- PSI
st.subheader("PSI vs training baseline")
baseline = load_baseline_scores()
if baseline is None:
    st.info("Baseline scores not found - run scripts/run_pipeline.py to generate reports/baseline_scores.npy.")
else:
    v = psi(baseline, result["score"].to_numpy())
    status = psi_status(v)
    color = {"stable": "green", "warning": "orange", "action_required": "red"}.get(status, "gray")
    st.markdown(f"Score PSI = **{v:.4f}** - status: **:{color}[{status}]**")
    st.caption("Thresholds: stable < 0.10, warning 0.10-0.25, action >= 0.25")

# --------------------------------------------------------- scorecard detail
st.subheader("Scorecard internals")
tab1, tab2, tab3 = st.tabs(["Points per bin", "Feature IV", "Coefficients"])
with tab1:
    pts_path = REPORTS_DIR / "scorecard_points.csv"
    if pts_path.exists():
        st.dataframe(pd.read_csv(pts_path), use_container_width=True, height=400)
    else:
        st.info("Run scripts/run_pipeline.py to export reports/scorecard_points.csv")
with tab2:
    iv_path = REPORTS_DIR / "iv_ranking.csv"
    if iv_path.exists():
        st.dataframe(pd.read_csv(iv_path).head(20), use_container_width=True)
    else:
        st.info("Run scripts/run_pipeline.py to export reports/iv_ranking.csv")
with tab3:
    st.dataframe(pipe.scorecard_.model_summary_, use_container_width=True)
