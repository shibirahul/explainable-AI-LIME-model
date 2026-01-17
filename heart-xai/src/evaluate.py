from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import ARTIFACTS_DIR, METRICS_PATH, MODEL_PATH
from src.data import get_data_splits


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    metrics = {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "brier_score": brier_score_loss(y_true, y_prob),
    }
    return metrics


def plot_roc(y_true, y_prob, out_path: Path) -> None:
    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.title("ROC Curve")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_confusion(y_true, y_pred, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm).plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_calibration(y_true, y_prob, out_path: Path) -> None:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    plt.figure()
    plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")
    plt.title("Calibration Curve")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.legend()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    splits = get_data_splits()

    y_prob = model.predict_proba(splits.X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = compute_metrics(splits.y_test, y_pred, y_prob)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_roc(splits.y_test, y_prob, ARTIFACTS_DIR / "roc_curve.png")
    plot_confusion(splits.y_test, y_pred, ARTIFACTS_DIR / "confusion_matrix.png")
    plot_calibration(splits.y_test, y_prob, ARTIFACTS_DIR / "calibration.png")

    print("Evaluation complete. Metrics saved to", METRICS_PATH)


if __name__ == "__main__":
    main()
