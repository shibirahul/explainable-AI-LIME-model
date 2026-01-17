from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    MODEL_BASELINE_PATH,
    MODEL_PATH,
    RANDOM_STATE,
)
from src.data import build_preprocessor, get_data_splits


def build_pipeline(model: RandomForestClassifier) -> Pipeline:
    preprocessor = build_preprocessor()
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )
    return pipeline


def train_baseline() -> Pipeline:
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipeline = build_pipeline(model)
    splits = get_data_splits()
    pipeline.fit(splits.X_train, splits.y_train)
    return pipeline


def train_tuned() -> Pipeline:
    model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    pipeline = build_pipeline(model)

    param_distributions = {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.5],
    }

    splits = get_data_splits()

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=15,
        scoring="roc_auc",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(splits.X_train, splits.y_train)

    best_pipeline = search.best_estimator_
    return best_pipeline


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Training baseline RandomForest...")
    baseline_pipeline = train_baseline()
    joblib.dump(baseline_pipeline, MODEL_BASELINE_PATH)
    print(f"Baseline model saved to {MODEL_BASELINE_PATH}")

    print("Training tuned RandomForest with CV...")
    tuned_pipeline = train_tuned()
    joblib.dump(tuned_pipeline, MODEL_PATH)
    print(f"Tuned model saved to {MODEL_PATH}")

    metadata = {
        "baseline_model_path": str(MODEL_BASELINE_PATH),
        "tuned_model_path": str(MODEL_PATH),
    }
    metadata_path = Path(ARTIFACTS_DIR) / "train_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Training metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
