from __future__ import annotations

import pandas as pd
import joblib
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import ARTIFACTS_DIR, FAIRNESS_PATH, MODEL_PATH
from src.data import get_data_splits


def compute_group_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else None,
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "brier_score": brier_score_loss(y_true, y_prob),
        "support": len(y_true),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    splits = get_data_splits()

    X_test = splits.X_test.copy()
    y_test = splits.y_test
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    results = []

    # Sex-based groups
    for sex_value, label in [(0, "female"), (1, "male")]:
        mask = X_test["sex"] == sex_value
        metrics = compute_group_metrics(y_test[mask], y_pred[mask], y_prob[mask])
        results.append({"group": f"sex_{label}", **metrics})

    # Age-based groups
    age_group = X_test["age"].apply(lambda x: "<55" if x < 55 else ">=55")
    for group_label in ["<55", ">=55"]:
        mask = age_group == group_label
        metrics = compute_group_metrics(y_test[mask], y_pred[mask], y_prob[mask])
        results.append({"group": f"age_{group_label}", **metrics})

    df = pd.DataFrame(results)
    df.to_csv(FAIRNESS_PATH, index=False)
    print(f"Fairness metrics saved to {FAIRNESS_PATH}")


if __name__ == "__main__":
    main()
