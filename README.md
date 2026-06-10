# Explainable Fraud Risk Scoring

## Project overview

This repository is a lightweight research prototype for **AI-assisted financial fraud detection**. It focuses on one narrow technical problem: detecting suspicious card-style transaction patterns using interpretable machine-learning features and comparing a simple baseline method with an improved model.

The prototype generates synthetic transaction data that mimics common fraud-risk signals, such as unusual transaction amount, high transaction velocity, merchant-risk exposure, cross-region activity, and account-age effects. It then trains and evaluates two methods:

1. **Baseline method:** Logistic Regression with standardized tabular features.
2. **Improved method:** Random Forest with engineered behavioral-risk features and model-based feature importance.

The goal is not to claim production readiness. The goal is to demonstrate a reproducible research implementation that connects financial-fraud analytics, machine learning, risk scoring, evaluation, and transparent decision support.

## Research problem

Financial institutions, payment platforms, public-benefit programs, and digital financial services all face fraud risks from abnormal transaction behavior. Many fraud-detection systems are either too simple to capture nonlinear behavior or too opaque to support review, auditability, and responsible deployment.

This repository studies the following research problem:

> Can a lightweight, interpretable machine-learning pipeline improve fraud-risk detection over a simple baseline while still producing transparent feature-level explanations suitable for analyst review?

The project treats fraud detection as a **binary risk classification problem** at the transaction level. Each transaction is assigned a fraud label in synthetic data, and the model estimates the probability that the transaction is suspicious.

## Why the topic matters

Financial fraud has direct national and public-interest relevance because it affects payment security, consumer protection, institutional trust, and the integrity of digital financial systems. In high-stakes environments, fraud models should not only be accurate but also explainable enough for human review. This prototype therefore emphasizes both predictive performance and interpretability.

## Repository structure

```text
explainable_fraud_risk_scoring/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  outputs/
    .gitkeep
```

## Installation

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

The project uses lightweight libraries only:

- pandas
- numpy
- scikit-learn
- matplotlib

## Quick start

From the repository root, run:

```bash
python experiments/run_experiment.py
```

This will:

1. Generate synthetic transaction data.
2. Build behavioral and risk features.
3. Train a baseline Logistic Regression model.
4. Train an improved Random Forest model.
5. Evaluate both models.
6. Save metrics and plots to the `outputs/` folder.

## Example output

After running the experiment, the console will print a comparison similar to:

```text
=== Model Comparison ===
Baseline Logistic Regression
  ROC-AUC:      0.77
  PR-AUC:       0.34
  F1:           0.35
  Recall:       0.64
  Precision:    0.24

Improved Random Forest
  ROC-AUC:      0.79
  PR-AUC:       0.36
  F1:           0.39
  Recall:       0.51
  Precision:    0.31
```

Exact values may vary slightly depending on the random seed and environment.

Generated files include:

```text
outputs/metrics.json
outputs/feature_importance.png
outputs/roc_curve_baseline.png
outputs/roc_curve_improved.png
outputs/precision_recall_curve_baseline.png
outputs/precision_recall_curve_improved.png
outputs/risk_score_distribution.png
```

## Methodology summary

The prototype follows a reproducible applied-research workflow:

1. **Synthetic data generation**
   - Simulates accounts, merchants, transaction amounts, merchant categories, geographic regions, time-of-day effects, and suspicious behavioral signals.
   - Fraud labels are generated using a controlled probability model that combines multiple risk factors.

2. **Feature engineering**
   - Creates transaction-level and account-level features.
   - Includes velocity indicators, unusual amount indicators, merchant-risk indicators, region mismatch flags, and account-age features.

3. **Baseline model**
   - Logistic Regression provides a transparent, widely used benchmark.

4. **Improved model**
   - Random Forest captures nonlinear interactions among risk factors while remaining lightweight enough for laptop execution.
   - Feature importance is used as a practical explanation layer.

5. **Evaluation**
   - Uses ROC-AUC, PR-AUC, F1, precision, recall, and confusion matrix.
   - PR-AUC is included because fraud detection often involves class imbalance.

6. **Visualization**
   - Produces model-comparison plots, feature-importance plots, and risk-score distribution charts.

More detail is available in `docs/methodology.md`.

## Limitations

This repository is a research prototype. It does not use real customer data, does not process personally identifiable information, and should not be deployed for real financial decisions without extensive validation, governance, fairness review, privacy controls, and domain-specific adaptation.

See `docs/limitations.md` for a more complete discussion.

## Future work

Possible extensions include:

- Replacing synthetic data with approved public fraud datasets.
- Adding temporal validation instead of random train/test splitting.
- Testing model robustness under changing fraud patterns.
- Adding fairness and bias diagnostics.
- Adding analyst-facing explanation summaries.
- Extending the pipeline to network-based fraud detection using transaction graphs.

## Disclaimer

This repository is a research prototype for educational and applied analytics demonstration purposes. It is not a production fraud-detection system and should not be used for real financial enforcement, denial, or compliance decisions without expert review and validation.
