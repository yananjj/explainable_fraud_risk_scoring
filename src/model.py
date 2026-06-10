"""
Improved fraud-risk model.

The improved method uses a Random Forest classifier. It remains lightweight
and laptop-friendly while capturing nonlinear interactions among behavioral
risk features.
"""

from __future__ import annotations

from typing import List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_improved_model(numeric_features: List[str], categorical_features: List[str]) -> Pipeline:
    """Build the improved Random Forest model pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=10,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def extract_feature_importance(
    fitted_pipeline: Pipeline,
    numeric_features: List[str],
    categorical_features: List[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """Extract feature importances from a fitted tree-based pipeline."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    classifier = fitted_pipeline.named_steps["classifier"]

    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
    feature_names = list(numeric_features) + cat_names

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    return importance.head(top_n).reset_index(drop=True)
