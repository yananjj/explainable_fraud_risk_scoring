"""
Basic tests for the fraud-risk scoring prototype.
"""

from src.data_generator import generate_synthetic_transactions
from src.preprocessing import add_engineered_features, get_feature_config


def test_data_generator_has_expected_columns():
    df = generate_synthetic_transactions(n_transactions=200, n_accounts=30, random_state=7)
    expected = {
        "transaction_id",
        "account_id",
        "amount",
        "merchant_category",
        "merchant_risk_score",
        "is_fraud",
    }
    assert expected.issubset(df.columns)
    assert len(df) == 200


def test_fraud_label_is_binary():
    df = generate_synthetic_transactions(n_transactions=500, n_accounts=50, random_state=11)
    assert set(df["is_fraud"].unique()).issubset({0, 1})


def test_engineered_features_exist():
    df = generate_synthetic_transactions(n_transactions=100, n_accounts=20, random_state=3)
    engineered = add_engineered_features(df)
    config = get_feature_config()
    for col in config.all_features:
        assert col in engineered.columns
