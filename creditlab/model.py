"""Preprocessing, probability calibration and evaluation."""
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, confusion_matrix, brier_score_loss, log_loss)
from sklearn.isotonic import IsotonicRegression

def pipeline(estimator=None):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=20))])
    prep = ColumnTransformer([("num", numeric, make_column_selector(dtype_include=np.number)),
                              ("cat", categorical, make_column_selector(dtype_exclude=np.number))], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", estimator if estimator is not None else LogisticRegression(max_iter=500))])

def calibrators(prob, y):
    p = np.asarray(prob).reshape(-1, 1)
    sigmoid = LogisticRegression().fit(p, y)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(p.ravel(), y)
    return {"sigmoid": sigmoid, "isotonic": isotonic}

def calibrated(kind, models, prob):
    p = np.asarray(prob)
    if kind == "raw":
        return p
    if kind == "sigmoid":
        return models[kind].predict_proba(p.reshape(-1, 1))[:, 1]
    return models[kind].predict(p)

def metrics(y, p, threshold=.5):
    pred = np.asarray(p) >= threshold
    p = np.asarray(p)
    y = np.asarray(y)
    ece = sum(abs(p[b].mean() - y[b].mean()) * b.sum()
              for b in [((p >= i/10) & (p < (i+1)/10 if i < 9 else p <= 1))
                        for i in range(10)] if b.any()) / len(p)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "calibration_error": float(ece)}

def expected_loss(pd, lgd, ead):
    if not (0 <= pd <= 1 and 0 <= lgd <= 1 and ead >= 0 and np.isfinite(ead)):
        raise ValueError("Invalid ECL inputs")
    return pd * lgd * ead
