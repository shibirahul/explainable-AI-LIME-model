from __future__ import annotations

from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "heart.csv"

EXPECTED_COLUMNS = {
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
}


def main() -> None:
    print("Downloading UCI Heart Disease (Cleveland) dataset...")
    heart = fetch_ucirepo(id=45)
    df = heart.data.features
    df["target"] = heart.data.targets

    df.columns = [c.strip() for c in df.columns]

    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df.to_csv(DATA_PATH, index=False)
    print(f"Saved dataset to {DATA_PATH}")


if __name__ == "__main__":
    main()
