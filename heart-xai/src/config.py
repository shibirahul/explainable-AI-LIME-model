from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_BASELINE_PATH = ARTIFACTS_DIR / "model_baseline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FAIRNESS_PATH = ARTIFACTS_DIR / "fairness_metrics.csv"
LIME_DIR = ARTIFACTS_DIR / "lime_examples"
LIME_GLOBAL_PATH = ARTIFACTS_DIR / "lime_global_importance.csv"

DATA_PATH = DATA_DIR / "heart.csv"

# Reproducibility
RANDOM_STATE = 42

# Split ratios
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Schema
TARGET_COL = "target"

NUMERIC_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-friendly feature labels for explanations and reporting
FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG",
    "thalach": "Max heart rate (exercise)",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression",
    "slope": "ST slope",
    "ca": "# major vessels",
    "thal": "Thalassemia test",
}

# LIME configuration
LIME_SAMPLE_COUNT = 10
LIME_NUM_FEATURES = 10

# Categorical value labels for clinician-friendly LIME outputs
CATEGORICAL_NAMES = {
    "sex": {0: "female", 1: "male"},
    "cp": {
        0: "typical angina",
        1: "atypical angina",
        2: "non-anginal pain",
        3: "asymptomatic",
    },
    "fbs": {0: "<= 120 mg/dl", 1: "> 120 mg/dl"},
    "restecg": {0: "normal", 1: "ST-T abnormality", 2: "left ventricular hypertrophy"},
    "exang": {0: "no", 1: "yes"},
    "slope": {0: "upsloping", 1: "flat", 2: "downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {0: "normal", 1: "fixed defect", 2: "reversible defect", 3: "unknown"},
}
