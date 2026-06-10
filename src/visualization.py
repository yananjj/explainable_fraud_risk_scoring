"""
Visualization utilities for experiment outputs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_feature_importance(importance_df, output_path: Path) -> None:
    """Save a horizontal bar chart of top model features."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = importance_df.sort_values("importance", ascending=True)
    plt.figure(figsize=(9, 6))
    plt.barh(ordered["feature"], ordered["importance"])
    plt.title("Top Feature Importances: Improved Fraud-Risk Model")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_roc_curves(models, X_test, y_test, output_path: Path) -> None:
    """Save ROC curves for model comparison."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    ax = plt.gca()
    for label, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=label, ax=ax)
    plt.title("ROC Curve Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_precision_recall_curves(models, X_test, y_test, output_path: Path) -> None:
    """Save precision-recall curves for model comparison."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    ax = plt.gca()
    for label, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, name=label, ax=ax)
    plt.title("Precision-Recall Curve Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_risk_score_distribution(model, X_test, y_test, output_path: Path) -> None:
    """Save a histogram comparing predicted risk for fraud and non-fraud cases."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_proba = model.predict_proba(X_test)[:, 1]
    fraud_scores = y_proba[y_test.to_numpy() == 1]
    nonfraud_scores = y_proba[y_test.to_numpy() == 0]

    plt.figure(figsize=(8, 5))
    plt.hist(nonfraud_scores, bins=30, alpha=0.6, label="Non-fraud")
    plt.hist(fraud_scores, bins=30, alpha=0.6, label="Fraud")
    plt.title("Predicted Fraud-Risk Score Distribution")
    plt.xlabel("Predicted fraud probability")
    plt.ylabel("Transaction count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
