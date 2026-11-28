"""Model bundle loading and per-connection scoring for the Zero Trust IDS dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "ztids_nslkdd.joblib"
SCORES = ROOT / "models" / "nslkdd_test_scores.csv.gz"
SAMPLES = ROOT / "samples" / "nslkdd_test_connections.csv"
RESULTS = ROOT / "results" / "results.json"

DECISION_STYLE = {
    "ALLOW": ("#22c55e", "Connection allowed. Risk is within the normal range."),
    "STEP-UP": ("#facc15", "Risk is elevated: require step-up authentication (MFA) before granting access."),
    "BLOCK": ("#ef4444", "High risk: connection blocked and logged for the security team."),
}


@st.cache_resource(show_spinner="Loading detection models…")
def bundle():
    return joblib.load(BUNDLE)


@st.cache_data
def results() -> dict:
    try:
        return json.loads(RESULTS.read_text())
    except Exception:
        return {}


@st.cache_data
def test_scores() -> pd.DataFrame:
    return pd.read_csv(SCORES)


@st.cache_data
def samples() -> pd.DataFrame:
    return pd.read_csv(SAMPLES)


def score(rows: pd.DataFrame) -> pd.DataFrame:
    """Score raw connections (NSL-KDD columns). Returns p_xgb, ae, risk and decision per row."""
    b = bundle()
    X = b["pipeline"].transform(rows[b["categorical"] + b["numeric"]]).astype(np.float32)
    p = b["xgb"].predict_proba(X)[:, 1]
    a = b["ae"].score(X)
    return pd.DataFrame({"p_xgb": p, "ae": a, "risk": np.maximum(p, a), "decision": b["policy"].decide(p, a)},
                        index=rows.index)


def explain(row: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """TreeSHAP contributions of XGBoost for one connection (positive = pushes towards 'attack')."""
    import xgboost as xgb
    b = bundle()
    X = b["pipeline"].transform(row[b["categorical"] + b["numeric"]]).astype(np.float32)
    c = b["xgb"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0, :-1]
    names = [n.split("__", 1)[-1] for n in b["feature_names"]]
    s = pd.Series(c, index=names)
    s = s[s.abs() > 1e-6]
    return s.reindex(s.abs().sort_values(ascending=False).index).head(top).rename("SHAP").to_frame()


def policy_eval(df: pd.DataFrame, p_step: float, p_block: float, a_step: float) -> dict:
    from ztids.policy import Policy
    dec = Policy(p_step=p_step, p_block=p_block, a_step=a_step).decide(df["p_xgb"].values, df["ae"].values)
    att, nor = df["y"].values == 1, df["y"].values == 0
    flagged = dec != "ALLOW"
    tp, fp = (flagged & att).sum(), (flagged & nor).sum()
    prec = tp / max(1, tp + fp)
    rec = flagged[att].mean()
    return {"detection": rec, "pass_through": (dec[att] == "ALLOW").mean(),
            "wrongful_block": (dec[nor] == "BLOCK").mean(), "normal_challenged": (dec[nor] == "STEP-UP").mean(),
            "unseen": flagged[att & df["unseen"].values].mean() if (att & df["unseen"].values).any() else float("nan"),
            "f1": 2 * prec * rec / max(1e-9, prec + rec), "decisions": pd.Series(dec).value_counts(),
            "by_category": pd.Series(flagged[att]).groupby(df["category"].values[att]).mean()}
