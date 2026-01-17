# Responsible AI Report - Heart Disease XAI

## Intended Use
- **Primary use:** Decision support for clinicians or care teams to triage patients for further testing.
- **Target users:** Clinicians and healthcare analysts; not intended for direct patient self-diagnosis.

## Non-Use
- Not for autonomous diagnosis, treatment decisions, or emergency care.
- Not for populations or settings that differ materially from the UCI Cleveland cohort without validation.

## Data Overview
- Dataset: UCI Heart Disease (Cleveland)
- Target: Binary disease label (target > 0 => disease)
- Features: age, sex, chest pain type, blood pressure, cholesterol, ECG, etc.

## Performance Summary
- Metrics reported: ROC-AUC, F1, precision, recall, confusion matrix, Brier score
- Final evaluation is performed **once** on the held-out test set.

## Fairness & Bias Checks
- Subgroup evaluation by **sex** (female vs male).
- Subgroup evaluation by **age group** (<55 vs >=55).
- Metrics: ROC-AUC, F1, precision, recall, Brier score, support.
- Limitations: subgroup sizes may be small, which can make metrics unstable.

## Interpretability Approach
- Local explanations via LIME (lime.lime_tabular) for individual predictions.
- Clinician-friendly explanation template generated per example.
- Global explanation summary via aggregated LIME feature weights across samples.

## Risks & Limitations
- Historical dataset may not reflect current population risk factors.
- Feature correlations can cause unstable local explanations.
- Sensitive attributes are limited; proxy groupings may not capture broader fairness concerns.

## Leakage Prevention
- Preprocessing is encapsulated in a `Pipeline` and fit only on training data.
- Hyperparameter tuning uses cross-validation only on the training set.
- Test set is used only once for final metrics and plots.

## Monitoring Plan
- Periodic recalibration checks (Brier score + calibration curves).
- Drift monitoring on input distributions and subgroup performance.
- Periodic review of clinician feedback on explanation usefulness.
