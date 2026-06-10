"""
Synthetic transaction-data generator for fraud-risk scoring.

The generator intentionally avoids real customer data. It creates controlled
fraud-risk patterns that can be used to evaluate whether a model learns
meaningful behavioral signals rather than memorizing identifiers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_transactions(
    n_transactions: int = 12000,
    n_accounts: int = 1500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic card-style transaction data.

    Parameters
    ----------
    n_transactions:
        Number of transaction rows to generate.
    n_accounts:
        Number of unique accounts.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Transaction-level dataset with a binary ``is_fraud`` label.
    """
    rng = np.random.default_rng(random_state)

    account_ids = rng.integers(0, n_accounts, size=n_transactions)
    account_age_days = rng.integers(1, 3650, size=n_transactions)

    merchant_categories = np.array(
        ["grocery", "fuel", "electronics", "travel", "luxury", "online_services"]
    )
    merchant_risk_map = {
        "grocery": 0.03,
        "fuel": 0.05,
        "electronics": 0.14,
        "travel": 0.12,
        "luxury": 0.18,
        "online_services": 0.10,
    }
    category_probs = np.array([0.30, 0.18, 0.16, 0.10, 0.08, 0.18])
    category = rng.choice(merchant_categories, size=n_transactions, p=category_probs)
    merchant_risk = np.array([merchant_risk_map[c] for c in category])

    # Account home regions and transaction regions.
    regions = np.array(["Northeast", "Midwest", "South", "West"])
    home_region = rng.choice(regions, size=n_transactions)
    same_region = rng.random(n_transactions) < 0.86
    tx_region = np.where(same_region, home_region, rng.choice(regions, size=n_transactions))
    region_mismatch = (home_region != tx_region).astype(int)

    hour = rng.integers(0, 24, size=n_transactions)
    night_tx = ((hour <= 5) | (hour >= 23)).astype(int)

    # Base spending distribution: log-normal, with category-specific inflation.
    category_amount_multiplier = {
        "grocery": 0.75,
        "fuel": 0.65,
        "electronics": 1.45,
        "travel": 1.80,
        "luxury": 2.20,
        "online_services": 0.95,
    }
    multipliers = np.array([category_amount_multiplier[c] for c in category])
    amount = rng.lognormal(mean=3.25, sigma=0.85, size=n_transactions) * multipliers
    amount = np.round(amount, 2)

    # Behavioral features generated before labels.
    transactions_last_24h = rng.poisson(lam=2.0, size=n_transactions)
    burst_flag = rng.random(n_transactions) < 0.08
    transactions_last_24h = transactions_last_24h + burst_flag * rng.integers(4, 11, size=n_transactions)

    failed_attempts_last_24h = rng.poisson(lam=0.15, size=n_transactions)
    failed_attempts_last_24h = failed_attempts_last_24h + burst_flag * rng.binomial(3, 0.35, size=n_transactions)

    # Account-specific median-like spending proxy.
    account_spend_profile = rng.lognormal(mean=3.15, sigma=0.55, size=n_accounts)
    expected_amount = account_spend_profile[account_ids] * multipliers
    amount_to_expected_ratio = amount / np.maximum(expected_amount, 1.0)
    high_amount = (amount_to_expected_ratio > 3.0).astype(int)

    new_account = (account_age_days < 45).astype(int)

    # Fraud-label probability combines multiple weak signals plus interactions.
    logit = (
        -4.25
        + 1.15 * high_amount
        + 0.95 * region_mismatch
        + 0.70 * night_tx
        + 0.22 * transactions_last_24h
        + 0.45 * failed_attempts_last_24h
        + 4.20 * merchant_risk
        + 0.85 * new_account
        + 0.75 * (region_mismatch * high_amount)
        + 0.45 * (night_tx * transactions_last_24h > 4)
    )

    fraud_prob = 1 / (1 + np.exp(-logit))
    is_fraud = rng.binomial(1, fraud_prob)

    # Inject a small set of difficult non-fraud outliers.
    legitimate_high_value = (rng.random(n_transactions) < 0.03) & (is_fraud == 0)
    amount[legitimate_high_value] *= rng.uniform(2.0, 4.0, legitimate_high_value.sum())

    df = pd.DataFrame(
        {
            "transaction_id": np.arange(n_transactions),
            "account_id": account_ids,
            "amount": amount,
            "merchant_category": category,
            "merchant_risk_score": merchant_risk,
            "account_age_days": account_age_days,
            "home_region": home_region,
            "transaction_region": tx_region,
            "region_mismatch": region_mismatch,
            "hour": hour,
            "night_transaction": night_tx,
            "transactions_last_24h": transactions_last_24h.astype(int),
            "failed_attempts_last_24h": failed_attempts_last_24h.astype(int),
            "amount_to_expected_ratio": amount_to_expected_ratio,
            "high_amount_flag": high_amount,
            "new_account_flag": new_account,
            "is_fraud": is_fraud,
        }
    )
    return df


if __name__ == "__main__":
    data = generate_synthetic_transactions()
    print(data.head())
    print(data["is_fraud"].value_counts(normalize=True).rename("fraud_rate"))
