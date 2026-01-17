# Heart Disease XAI Project

Explainable AI for disease prediction using the UCI Heart Disease (Cleveland) dataset.
The project trains a Random Forest classifier, adds LIME explanations, and includes
responsible AI checks for fairness and calibration.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download data

```bash
python data/download_data.py
```

## Train models (baseline + tuned)

```bash
python -m src.train
```

## Evaluate and create plots

```bash
python -m src.evaluate
```

## LIME explanations (local + global aggregation)

```bash
python -m src.explain_lime
```

## Fairness checks

```bash
python -m src.fairness
```

## Notebook-style end-to-end run

```bash
python notebooks/01_end_to_end_heart_xai.py
```

## Outputs

Artifacts are saved to `artifacts/`, including:
- `model.joblib` (tuned model)
- `metrics.json`
- `roc_curve.png`, `confusion_matrix.png`, `calibration.png`
- `lime_examples/` with HTML and clinician summaries
- `lime_global_importance.csv`
- `fairness_metrics.csv`

## Notes on leakage prevention
All preprocessing (imputation, scaling, one-hot encoding) is inside a scikit-learn
`Pipeline` and only fit on the training data. The test set is only used once for
final evaluation.
