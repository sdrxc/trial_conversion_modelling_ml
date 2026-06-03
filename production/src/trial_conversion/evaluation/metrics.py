from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ThresholdResult:
    threshold: float
    f1: float


def find_best_threshold(y_true: np.ndarray, proba: np.ndarray) -> ThresholdResult:
    p, r, t = precision_recall_curve(y_true, proba)
    f1_curve = 2 * p * r / (p + r + 1e-12)
    best_idx = int(np.argmax(f1_curve[:-1]))
    return ThresholdResult(threshold=float(t[best_idx]), f1=float(f1_curve[best_idx]))


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    if threshold is None:
        thr_result = find_best_threshold(y_true, proba)
        threshold = thr_result.threshold

    preds_t = (proba >= threshold).astype(int)
    preds_05 = (proba >= 0.5).astype(int)
    return {
        "f1@0.5": float(f1_score(y_true, preds_05, zero_division=0)),
        "f1@tuned": float(f1_score(y_true, preds_t, zero_division=0)),
        "best_thr": float(threshold),
        "precision@t": float(precision_score(y_true, preds_t, zero_division=0)),
        "recall@t": float(recall_score(y_true, preds_t, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
    }
