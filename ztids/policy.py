"""Zero Trust policy: turn detector scores into ALLOW, STEP-UP (MFA) or BLOCK, and score the outcome.

Design: the supervised XGBoost model recognizes KNOWN attack patterns, so its calibrated probability may
challenge (>= p_step) or block (>= p_block) a connection. The autoencoder only says "this does not look like
normal traffic"; that is a reason to verify (STEP-UP / MFA), not proof of an attack, so by default it can only
challenge. The final decision is the stricter of the two.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ALLOW, STEP_UP, BLOCK = "ALLOW", "STEP-UP", "BLOCK"
INF = float("inf")


@dataclass
class Policy:
    p_step: float = 0.5      # XGBoost probability -> STEP-UP
    p_block: float = 0.9     # XGBoost probability -> BLOCK
    a_step: float = INF      # autoencoder anomaly score -> STEP-UP
    a_block: float = INF     # autoencoder anomaly score -> BLOCK (disabled in the hybrid)

    def decide(self, p: np.ndarray, a: np.ndarray) -> np.ndarray:
        level = np.zeros(len(p), dtype=int)
        level = np.maximum(level, np.where(p >= self.p_block, 2, np.where(p >= self.p_step, 1, 0)))
        level = np.maximum(level, np.where(a >= self.a_block, 2, np.where(a >= self.a_step, 1, 0)))
        return np.array([ALLOW, STEP_UP, BLOCK])[level]

    @staticmethod
    def risk(p: np.ndarray, a: np.ndarray) -> np.ndarray:
        """A single 0-1 risk number for display and ROC-AUC."""
        return np.maximum(p, a)


def hybrid_policy(a_val_normal: np.ndarray, max_challenge_rate: float = 0.10) -> Policy:
    """XGBoost 0.5 / 0.9, plus an autoencoder STEP-UP threshold set so that at most `max_challenge_rate`
    of NORMAL validation connections are challenged by the autoencoder."""
    return Policy(a_step=float(np.quantile(a_val_normal, 1 - max_challenge_rate)))


def xgboost_policy() -> Policy:
    return Policy()


def autoencoder_policy(a_val_normal: np.ndarray, max_challenge_rate=0.10, max_block_rate=0.03) -> Policy:
    return Policy(p_step=INF, p_block=INF,
                  a_step=float(np.quantile(a_val_normal, 1 - max_challenge_rate)),
                  a_block=float(np.quantile(a_val_normal, 1 - max_block_rate)))


def policy_metrics(y: np.ndarray, decision: np.ndarray, risk: np.ndarray) -> dict:
    y = np.asarray(y)
    att, nor = y == 1, y == 0
    flagged = decision != ALLOW
    return {
        "n": int(len(y)),
        "detection_rate": float(flagged[att].mean()),                 # attacks challenged or blocked
        "block_rate_attacks": float((decision[att] == BLOCK).mean()),
        "pass_through": float((decision[att] == ALLOW).mean()),       # attacks allowed straight through
        "wrongful_block": float((decision[nor] == BLOCK).mean()),     # legitimate connections blocked
        "normal_challenged": float((decision[nor] == STEP_UP).mean()),
        "f1": float(f1_score(y, flagged)),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged)),
        "roc_auc": float(roc_auc_score(y, risk)),
        "decisions": {k: int((decision == k).sum()) for k in (ALLOW, STEP_UP, BLOCK)},
    }


def classifier_metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    y = np.asarray(y)
    return {
        "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, prob)),
    }


def detection_by_group(flagged: np.ndarray, groups, mask=None) -> dict:
    import pandas as pd
    s = pd.Series(np.asarray(flagged))
    g = pd.Series(np.asarray(groups))
    if mask is not None:
        m = np.asarray(mask)
        s, g = s[m], g[m]
    return {k: {"n": int(len(v)), "detected": float(v.mean())} for k, v in s.groupby(g)}
