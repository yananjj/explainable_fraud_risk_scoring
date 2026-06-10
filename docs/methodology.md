# Methodology

## 1. Research objective

This repository implements a focused research prototype for explainable financial fraud-risk scoring. The central question is whether a lightweight machine-learning model with interpretable behavioral features can improve transaction-level fraud detection over a simple baseline while remaining easy to inspect and reproduce.

The prototype uses synthetic transaction data so that the repository can be shared and executed without exposing private financial records.

## 2. Data-generation design

The data generator creates synthetic card-style transactions with the following fields:

- transaction amount
- merchant category
- merchant risk score
- account age
- home region and transaction region
- transaction hour
- number of transactions in the past 24 hours
- failed attempts in the past 24 hours
- account-specific expected spending proxy
- binary fraud label

Fraud labels are produced using a controlled probabilistic mechanism. The label probability increases when a transaction shows patterns such as:

- unusually high amount relative to expected account behavior
- transaction region mismatch
- high transaction velocity
- failed attempts
- night-time activity
- high-risk merchant category
- new-account behavior
- interaction between cross-region and high-value activity

This approach creates a realistic research setting where fraud is not determined by one feature alone. Instead, the model must learn combinations of weak signals.

## 3. Feature engineering

The preprocessing module creates interpretable features, including:

- `log_amount`
- `velocity_risk`
- `cross_region_high_value`
- `new_account_high_velocity`
- `merchant_amount_interaction`
- `night_velocity_interaction`

These features are intentionally analyst-readable. They support a practical explanation layer because they correspond to understandable behavioral concepts.

## 4. Baseline method

The baseline model is Logistic Regression with standardized numeric features and one-hot encoded categorical features.

This baseline is useful because:

- it is easy to understand
- it is common in risk-scoring problems
- it provides a transparent benchmark
- it tests whether engineered features contain useful linear signal

## 5. Improved method

The improved model is a Random Forest classifier with class balancing. It is selected because:

- it captures nonlinear feature interactions
- it performs well on tabular risk-scoring data
- it runs quickly on a laptop
- it provides model-based feature importance
- it avoids heavy deep-learning dependencies

The improved model is not presented as a final production model. It is used as a research implementation to test whether nonlinear modeling improves fraud-risk detection in a reproducible setting.

## 6. Evaluation metrics

The project reports:

- ROC-AUC
- PR-AUC
- F1 score
- precision
- recall
- confusion matrix

PR-AUC is especially important because fraud detection is often imbalanced. Recall is also important because missed fraud cases can be costly, while precision is important because excessive false positives can create operational burden and unfair customer friction.

## 7. Explainability approach

The prototype uses feature importance from the Random Forest as a lightweight explanation method. This is not a complete explainable-AI solution, but it provides a practical way to identify which signals most influenced model behavior.

The goal is to show that fraud detection can be evaluated not only by accuracy but also by whether its signals are understandable enough for review.

## 8. Reproducibility

The experiment uses fixed random seeds and a single command:

```bash
python experiments/run_experiment.py
```

The command regenerates data, trains both models, evaluates performance, and saves visual outputs.
