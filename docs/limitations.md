# Limitations

## Synthetic data

The repository uses synthetic data rather than real transaction records. This makes the project safe and reproducible, but it also means the results should not be interpreted as evidence of real-world deployment performance.

## Simplified fraud patterns

The fraud-generation process includes realistic behavioral ideas, but real fraud patterns are more complex. Real attacks may involve coordinated networks, mule accounts, identity theft, device fingerprinting, merchant collusion, or rapidly changing adversarial strategies.

## No production controls

This prototype does not include production requirements such as:

- privacy review
- secure data handling
- model monitoring
- adversarial testing
- human appeal processes
- regulatory compliance checks
- fairness and disparate-impact analysis
- real-time inference infrastructure

## Limited explainability

Feature importance provides a useful first explanation layer, but it does not fully explain individual predictions. A stronger version could add local explanations, analyst narratives, model cards, and decision-review workflows.

## Random train/test split

The current experiment uses a stratified random split. A more realistic financial-risk evaluation would use time-based validation to test whether the model generalizes to future fraud behavior.

## Future work

Future versions could include:

1. Public benchmark fraud datasets.
2. Time-window validation.
3. Drift detection for changing fraud behavior.
4. Graph-based features for account and merchant relationships.
5. Fairness and false-positive burden analysis.
6. Local explanation reports for high-risk transactions.
7. Human-in-the-loop review simulation.
