"""Model evaluation helpers for churn prediction."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationResult:
    """Container for key binary classification metrics."""

    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict:
        return asdict(self)


def choose_threshold(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    target_recall: float = 0.85,
) -> float:
    """Choose a probability threshold optimized for churn recall.

    Business reasoning:
    - Churn is a risk-prevention use case.
    - Missing a likely churner can be more expensive than contacting a customer
      who may not churn.
    - We first look for thresholds that reach the desired recall, then choose the
      one with the best F1 among those candidates.
    """
    y_true_array = np.asarray(list(y_true))
    y_prob_array = np.asarray(list(y_prob))

    precision, recall, thresholds = precision_recall_curve(y_true_array, y_prob_array)

    # precision and recall have one extra item compared with thresholds.
    candidates = []
    for idx, threshold in enumerate(thresholds):
        rec = recall[idx]
        prec = precision[idx]
        f1 = 0.0 if (prec + rec) == 0 else 2 * (prec * rec) / (prec + rec)
        if rec >= target_recall:
            candidates.append((f1, rec, prec, float(threshold)))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[2]), reverse=True)
        return candidates[0][3]

    # Fallback: maximize F2 when target recall is not reachable with useful balance.
    best_threshold = 0.50
    best_f2 = -1.0
    beta = 2
    for idx, threshold in enumerate(thresholds):
        rec = recall[idx]
        prec = precision[idx]
        if prec + rec == 0:
            f2 = 0.0
        else:
            f2 = (1 + beta**2) * (prec * rec) / ((beta**2 * prec) + rec)
        if f2 > best_f2:
            best_f2 = f2
            best_threshold = float(threshold)
    return best_threshold


def evaluate_binary_classifier(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float = 0.50,
) -> EvaluationResult:
    """Evaluate a binary classifier using probabilities and a threshold."""
    y_true_array = np.asarray(list(y_true))
    y_prob_array = np.asarray(list(y_prob))
    y_pred = (y_prob_array >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_array, y_pred).ravel()

    return EvaluationResult(
        threshold=float(threshold),
        accuracy=float(accuracy_score(y_true_array, y_pred)),
        precision=float(precision_score(y_true_array, y_pred, zero_division=0)),
        recall=float(recall_score(y_true_array, y_pred, zero_division=0)),
        f1_score=float(f1_score(y_true_array, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true_array, y_prob_array)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def classification_report_dataframe(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float,
) -> pd.DataFrame:
    """Return a classification report as a DataFrame."""
    y_pred = (np.asarray(list(y_prob)) >= threshold).astype(int)
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Not Churn", "Churn"],
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).transpose()
