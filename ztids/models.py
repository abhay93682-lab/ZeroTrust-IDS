"""Feature pipeline, the five baseline classifiers, the autoencoder and the hybrid risk scorer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier


def signed_log1p(a):
    return np.sign(a) * np.log1p(np.abs(a))


def feature_pipeline(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    """One-hot for categorical columns; log1p + standardization for numeric columns."""
    num = Pipeline([("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler())])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", num, numeric),
    ])


def baseline_models(seed: int = 42, pos_weight: float = 1.0) -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced_subsample",
                                                random_state=seed),
        "SVM (linear, calibrated)": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", dual="auto",
                                                                    max_iter=5000), cv=3),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.9,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight, tree_method="hist",
                                 eval_metric="logloss", n_jobs=-1, random_state=seed),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=200,
                                              random_state=seed),
    }


class AutoencoderScorer:
    """Autoencoder trained ONLY on normal traffic. Anomaly score = reconstruction error, turned into the
    fraction of normal validation connections with a smaller error (an empirical CDF in [0, 1])."""

    def __init__(self, hidden=(64, 16, 64), seed: int = 42):
        self.ae = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", early_stopping=True,
                               max_iter=200, random_state=seed)
        self.ref = None

    def error(self, X: np.ndarray) -> np.ndarray:
        return np.mean((self.ae.predict(X) - X) ** 2, axis=1)

    def fit(self, X_normal: np.ndarray, X_normal_val: np.ndarray):
        self.ae.fit(X_normal, X_normal)
        self.ref = np.sort(self.error(X_normal_val))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, self.error(X), side="right") / len(self.ref)


class HybridScorer:
    """Risk = max(XGBoost attack probability, autoencoder anomaly score).
    The supervised model catches known attack patterns; the autoencoder flags traffic that does not look
    like normal traffic, which is what lets it catch attack types never seen in training."""

    def __init__(self, xgb, ae: AutoencoderScorer):
        self.xgb, self.ae = xgb, ae

    def components(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.xgb.predict_proba(X)[:, 1], self.ae.score(X)

    def risk(self, X: np.ndarray) -> np.ndarray:
        p, a = self.components(X)
        return np.maximum(p, a)


def to_frame(X: np.ndarray, names) -> pd.DataFrame:
    return pd.DataFrame(X, columns=list(names))
