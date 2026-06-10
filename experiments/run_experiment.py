"""
Run the complete fraud-risk scoring experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Make src imports work when running from repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.model_selection import train_test_split

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_transactions
from src.evaluation import evaluate_classifier, print_metric_block
from src.model import build_improved_model, extract_feature_importance
from src.preprocessing import add_engineered_features, get_feature_config
from src.visualization import (
    plot_feature_importance,
    plot_precision_recall_curves,
    plot_risk_score_distribution,
    plot_roc_curves,
)


def main() -> None:
    """Execute the reproducible experiment."""
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    data = generate_synthetic_transactions(
        n_transactions=12000,
        n_accounts=1500,
        random_state=42,
    )
    data = add_engineered_features(data)
    feature_config = get_feature_config()

    y = data["is_fraud"]

    # Baseline: a traditional, smaller feature set that excludes the strongest
    # behavioral interaction features. This gives a fair benchmark for the
    # improved model's engineered risk-signal pipeline.
    baseline_numeric = [
        "log_amount",
        "merchant_risk_score",
        "account_age_days",
        "region_mismatch",
        "night_transaction",
        "transactions_last_24h",
    ]
    baseline_categorical = ["merchant_category"]

    X_baseline = data[baseline_numeric + baseline_categorical]
    X_improved = data[feature_config.all_features]

    (
        Xb_train,
        Xb_test,
        Xi_train,
        Xi_test,
        y_train,
        y_test,
    ) = train_test_split(
        X_baseline,
        X_improved,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    baseline = build_baseline_model(baseline_numeric, baseline_categorical)
    improved = build_improved_model(
        feature_config.numeric_features,
        feature_config.categorical_features,
    )

    baseline.fit(Xb_train, y_train)
    improved.fit(Xi_train, y_train)

    baseline_metrics = evaluate_classifier(baseline, Xb_test, y_test)
    improved_metrics = evaluate_classifier(improved, Xi_test, y_test)

    metrics = {
        "dataset": {
            "n_transactions": int(len(data)),
            "fraud_rate": float(data["is_fraud"].mean()),
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
        },
        "baseline_logistic_regression": baseline_metrics,
        "improved_random_forest": improved_metrics,
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    importance = extract_feature_importance(
        improved,
        feature_config.numeric_features,
        feature_config.categorical_features,
    )
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    plot_feature_importance(importance, output_dir / "feature_importance.png")
    plot_roc_curves(
        {
            "Baseline Logistic Regression": baseline,
        },
        Xb_test,
        y_test,
        output_dir / "roc_curve_baseline.png",
    )
    plot_roc_curves(
        {
            "Improved Random Forest": improved,
        },
        Xi_test,
        y_test,
        output_dir / "roc_curve_improved.png",
    )
    plot_precision_recall_curves(
        {
            "Baseline Logistic Regression": baseline,
        },
        Xb_test,
        y_test,
        output_dir / "precision_recall_curve_baseline.png",
    )
    plot_precision_recall_curves(
        {
            "Improved Random Forest": improved,
        },
        Xi_test,
        y_test,
        output_dir / "precision_recall_curve_improved.png",
    )
    plot_risk_score_distribution(
        improved,
        Xi_test,
        y_test,
        output_dir / "risk_score_distribution.png",
    )

    print("\n=== Model Comparison ===")
    print_metric_block("Baseline Logistic Regression", baseline_metrics)
    print()
    print_metric_block("Improved Random Forest", improved_metrics)
    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
