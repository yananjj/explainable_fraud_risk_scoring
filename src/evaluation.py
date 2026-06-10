"""
Evaluation utilities for fraud-risk classification.
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test, y_test, threshold: float = 0.5) -> Dict[str, Any]:
    """Evaluate a fitted classifier using fraud-relevant metrics."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "mean_predicted_risk": float(np.mean(y_proba)),
    }


def print_metric_block(title: str, metrics: Dict[str, Any]) -> None:
    """Print a compact model-evaluation block."""
    print(title)
    print(f"  ROC-AUC:      {metrics['roc_auc']:.3f}")
    print(f"  PR-AUC:       {metrics['pr_auc']:.3f}")
    print(f"  F1:           {metrics['f1']:.3f}")
    print(f"  Recall:       {metrics['recall']:.3f}")
    print(f"  Precision:    {metrics['precision']:.3f}")
