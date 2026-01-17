from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import re

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CATEGORICAL_NAMES,
    FEATURE_LABELS,
    LIME_DIR,
    LIME_GLOBAL_PATH,
    LIME_NUM_FEATURES,
    LIME_SAMPLE_COUNT,
    MODEL_PATH,
)
from src.data import get_data_splits


def build_explainer(X_train: pd.DataFrame) -> LimeTabularExplainer:
    feature_names = list(X_train.columns)
    categorical_indices = [feature_names.index(col) for col in CATEGORICAL_FEATURES]

    categorical_names = {}
    for col in CATEGORICAL_FEATURES:
        idx = feature_names.index(col)
        known_labels = CATEGORICAL_NAMES.get(col, {})
        observed_values = sorted(X_train[col].dropna().unique().tolist())
        categorical_names[idx] = {
            value: known_labels.get(value, str(value)) for value in observed_values
        }

    explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=feature_names,
        class_names=["No Disease", "Disease"],
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        discretize_continuous=True,
        mode="classification",
        random_state=42,
    )
    return explainer


def clinician_summary(feature_list: List[tuple], probability: float) -> str:
    top_factors = ", ".join([f"{name} ({weight:+.2f})" for name, weight in feature_list[:3]])
    summary = (
        f"Predicted probability of disease is {probability:.2f}. "
        f"Top contributing factors: {top_factors}. "
        "Positive weights increase risk; negative weights reduce risk."
    )
    return summary


def translate_feature_string(text: str, label_map: Dict[str, str]) -> str:
    if not label_map:
        return text

    pattern = r"\b(" + "|".join(re.escape(key) for key in label_map.keys()) + r")\b"
    return re.sub(pattern, lambda m: label_map.get(m.group(1), m.group(1)), text)


def translate_explanation_list(
    explanation_list: List[tuple], label_map: Dict[str, str]
) -> List[tuple]:
    return [(translate_feature_string(name, label_map), weight) for name, weight in explanation_list]


def translate_html(html: str, label_map: Dict[str, str]) -> str:
    if not label_map:
        return html

    def replace_block(pattern: str, html_text: str) -> str:
        def _block_replacer(match: re.Match) -> str:
            block = match.group(1)

            def _string_replacer(m: re.Match) -> str:
                text = m.group(1)
                translated = translate_feature_string(text, label_map)
                return f"\"{translated}\""

            updated_block = re.sub(r"\"([^\"]+)\"", _string_replacer, block)
            return match.group(0).replace(block, updated_block)

        return re.sub(pattern, _block_replacer, html_text, flags=re.DOTALL)

    html = replace_block(r"exp\.show\((\[[\s\S]*?\])\s*,\s*\d+\s*,\s*exp_div\);", html)
    html = replace_block(
        r"exp\.show_raw_tabular\((\[[\s\S]*?\])\s*,\s*\d+\s*,\s*raw_div\);",
        html,
    )
    return html


def aggregate_lime_importance(explanations: List[List[tuple]]) -> pd.DataFrame:
    scores: Dict[str, float] = {}
    for exp in explanations:
        for feature, weight in exp:
            scores[feature] = scores.get(feature, 0.0) + abs(weight)

    rows = [
        {"feature": feature, "importance": importance / len(explanations)}
        for feature, importance in scores.items()
    ]
    df = pd.DataFrame(rows).sort_values(by="importance", ascending=False)
    return df


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    LIME_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    splits = get_data_splits()
    feature_names = list(splits.X_train.columns)

    def predict_proba_wrapper(data: np.ndarray) -> np.ndarray:
        data_df = pd.DataFrame(data, columns=feature_names)
        return model.predict_proba(data_df)

    explainer = build_explainer(splits.X_train)

    explanations = []
    sample_count = min(LIME_SAMPLE_COUNT, len(splits.X_test))

    for idx in range(sample_count):
        instance = splits.X_test.iloc[idx]
        probability = model.predict_proba(pd.DataFrame([instance]))[0, 1]
        explanation = explainer.explain_instance(
            instance.values,
            predict_proba_wrapper,
            num_features=LIME_NUM_FEATURES,
        )
        explanation_list = explanation.as_list()
        translated_list = translate_explanation_list(explanation_list, FEATURE_LABELS)
        explanations.append(explanation_list)

        html_path = LIME_DIR / f"lime_example_{idx + 1}.html"
        html_content = translate_html(explanation.as_html(), FEATURE_LABELS)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        summary = clinician_summary(translated_list, probability)
        text_path = LIME_DIR / f"lime_example_{idx + 1}.txt"
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(summary)

        if idx == 0:
            preview = [name for name, _ in translated_list[:5]]
            print("LIME translation preview:", preview)

    global_importance = aggregate_lime_importance(explanations)
    global_importance.to_csv(LIME_GLOBAL_PATH, index=False)

    print(f"Saved {sample_count} LIME explanations to {LIME_DIR}")
    print(f"Global LIME importance saved to {LIME_GLOBAL_PATH}")


if __name__ == "__main__":
    main()
