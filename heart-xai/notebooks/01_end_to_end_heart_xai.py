# %% [markdown]
# # Explainable AI for Disease Prediction (Heart Disease)
# End-to-end workflow: download data, train model, evaluate, explain with LIME,
# run fairness checks, and compute transparency scoring framework.

# %%
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DATA_PATH,
    LIME_DIR,
    LIME_GLOBAL_PATH,
    METRICS_PATH,
    MODEL_PATH,
)
from src.data import get_data_splits
from src.evaluate import compute_metrics
from src.explain_lime import build_explainer, clinician_summary
from src.fairness import compute_group_metrics

# %% [markdown]
# ## 1) Ensure data is available

# %%
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Run data/download_data.py first."
    )

# %% [markdown]
# ## 2) Load model and data splits

# %%
splits = get_data_splits()
model = joblib.load(MODEL_PATH)

# %% [markdown]
# ## 3) Evaluate on test set

# %%
y_prob = model.predict_proba(splits.X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

metrics = compute_metrics(splits.y_test, y_pred, y_prob)
metrics

# %% [markdown]
# ## 4) LIME local explanations

# %%
explainer = build_explainer(splits.X_train)
example_idx = 0
instance = splits.X_test.iloc[example_idx]
probability = model.predict_proba(pd.DataFrame([instance]))[0, 1]

explanation = explainer.explain_instance(
    instance.values,
    model.predict_proba,
    num_features=10,
)
explanation.as_list()

# %%
clinician_summary(explanation.as_list(), probability)

# %% [markdown]
# ## 5) Global LIME summary

# %%
if LIME_GLOBAL_PATH.exists():
    global_importance = pd.read_csv(LIME_GLOBAL_PATH)
    global_importance.head(10)
else:
    print("Run src/explain_lime.py to generate global LIME importances.")

# %% [markdown]
# ## 6) Fairness metrics by subgroup

# %%
X_test = splits.X_test.copy()
metrics_list = []

# Sex-based
for sex_value, label in [(0, "female"), (1, "male")]:
    mask = X_test["sex"] == sex_value
    group_metrics = compute_group_metrics(
        splits.y_test[mask], y_pred[mask], y_prob[mask]
    )
    metrics_list.append({"group": f"sex_{label}", **group_metrics})

# Age-based
age_group = X_test["age"].apply(lambda x: "<55" if x < 55 else ">=55")
for group_label in ["<55", ">=55"]:
    mask = age_group == group_label
    group_metrics = compute_group_metrics(
        splits.y_test[mask], y_pred[mask], y_prob[mask]
    )
    metrics_list.append({"group": f"age_{group_label}", **group_metrics})

pd.DataFrame(metrics_list)

# %% [markdown]
# ## 7) Transparency scoring framework
# This is a *template* for measuring transparency improvements.
# You should collect ratings from clinicians/users after showing predictions.

# %%
# Select 10 examples
sample_indices = splits.X_test.sample(n=10, random_state=42).index

# Placeholder rating rubric: clarity/actionability scores from 1-5
# Fill these in after a user study (do not invent scores).
ratings_without_explanations = [
    # e.g., 2, 3, 2, ...
]
ratings_with_explanations = [
    # e.g., 4, 4, 3, ...
]

# Compute transparency improvement once you have ratings
if ratings_without_explanations and ratings_with_explanations:
    mean_without = np.mean(ratings_without_explanations)
    mean_with = np.mean(ratings_with_explanations)
    transparency_improvement = ((mean_with - mean_without) / mean_without) * 100
    transparency_improvement
else:
    print(
        "Add rubric ratings to compute transparency improvement. "
        "Formula: ((mean_with - mean_without) / mean_without) * 100"
    )
