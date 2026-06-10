"""
Preprocessing and feature engineering utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET_COLUMN = "is_fraud"


@dataclass
class FeatureConfig:
    """Stores the feature columns used by the models."""

    numeric_features: List[str]
    categorical_features: List[str]

    @property
    def all_features(self) -> List[str]:
        return self.numeric_features + self.categorical_features


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional interpretable fraud-risk features.

    The features are designed to be explainable and analyst-readable.
    """
    data = df.copy()

    data["log_amount"] = (data["amount"] + 1).apply(lambda x: __import__("math").log(x))
    data["velocity_risk"] = (
        data["transactions_last_24h"] * 0.6 + data["failed_attempts_last_24h"] * 1.4
    )
    data["cross_region_high_value"] = (
        (data["region_mismatch"] == 1) & (data["high_amount_flag"] == 1)
    ).astype(int)
    data["new_account_high_velocity"] = (
        (data["new_account_flag"] == 1) & (data["transactions_last_24h"] >= 5)
    ).astype(int)
    data["merchant_amount_interaction"] = (
        data["merchant_risk_score"] * data["amount_to_expected_ratio"]
    )
    data["night_velocity_interaction"] = (
        data["night_transaction"] * data["transactions_last_24h"]
    )
    return data


def get_feature_config() -> FeatureConfig:
    """Return the feature configuration used in experiments."""
    numeric_features = [
        "log_amount",
        "merchant_risk_score",
        "account_age_days",
        "region_mismatch",
        "night_transaction",
        "transactions_last_24h",
        "failed_attempts_last_24h",
        "amount_to_expected_ratio",
        "high_amount_flag",
        "new_account_flag",
        "velocity_risk",
        "cross_region_high_value",
        "new_account_high_velocity",
        "merchant_amount_interaction",
        "night_velocity_interaction",
    ]
    categorical_features = ["merchant_category", "home_region", "transaction_region"]
    return FeatureConfig(numeric_features=numeric_features, categorical_features=categorical_features)


def build_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, FeatureConfig]:
    """Return train/test data using the configured features."""
    data = add_engineered_features(df)
    config = get_feature_config()

    X = data[config.all_features]
    y = data[TARGET_COLUMN]

    return (*train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y), config)
