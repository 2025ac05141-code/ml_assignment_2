"""
train_models.py
----------------
Trains 5 classification models (Logistic Regression, Decision Tree,
K-Nearest Neighbors, Gaussian Naive Bayes, Random Forest) on the
UCI Cervical Cancer (Risk Factors) dataset, evaluates them on a
held-out test split, and saves:
  - one fitted scikit-learn Pipeline (imputation + scaling/encoding + model)
    per algorithm under model/*.pkl
  - the held-out test data (raw, untransformed feature columns + true label)
    as test_data.csv at the project root, for use by the Streamlit app
  - a metrics comparison table as model/metrics_comparison.csv

Run with:  python model/train_models.py
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = "data/cervical_cancer_risk_factors_full.csv"
TARGET = "Biopsy"

# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, na_values="?")

# Other diagnostic-test columns are alternative screening results for the
# *same* underlying condition as the target and would leak the answer, so
# they are excluded from the feature set (this mirrors how the dataset is
# used in the UCI documentation and published research on it).
LEAKAGE_COLS = ["Hinselmann", "Schiller", "Citology", "Dx", "Dx:Cancer", "Dx:CIN", "Dx:HPV"]

# These two columns are >90% missing (only recorded for the ~55 women who
# already had a positive diagnosis) and are dropped to avoid unreliable
# imputation on mostly-missing data.
HIGH_MISSING_COLS = ["STDs: Time since first diagnosis", "STDs: Time since last diagnosis"]

df = df.drop(columns=LEAKAGE_COLS + HIGH_MISSING_COLS)

y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET])

NUM_COLS = X.columns.tolist()  # all remaining columns are numeric/binary-numeric

print(f"Total features: {X.shape[1]}")
print(f"Total instances: {X.shape[0]}")
print(f"Class balance -> No (0): {(y==0).sum()}  Yes (1): {(y==1).sum()}")

# ---------------------------------------------------------------------
# 2. Train / test split (stratified, 80/20)
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Save the held-out test set (raw columns + true label) for the Streamlit app
test_export = X_test.copy()
test_export[TARGET] = y_test.values
test_export.to_csv("test_data.csv", index=False)
print(f"Saved test_data.csv with shape {test_export.shape}")

# ---------------------------------------------------------------------
# 3. Shared preprocessing: median-impute missing values, then scale
# ---------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUM_COLS),
    ]
)

# ---------------------------------------------------------------------
# 4. Define the 5 required models
# ---------------------------------------------------------------------
# The target is heavily imbalanced (~6.4% positive Biopsy=1), so models that
# support class_weight use "balanced" weighting to avoid trivially predicting
# the majority class every time. kNN and Gaussian Naive Bayes have no direct
# class_weight equivalent, which is discussed in the README observations.
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", random_state=RANDOM_STATE
    ),
    "kNN": KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": GaussianNB(),
    "Random Forest (Ensemble)": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE
    ),
}

results = []
for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_test, y_pred),
    }
    results.append(metrics)

    filename = "model/" + name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".pkl"
    joblib.dump(pipe, filename)
    print(f"Saved {filename}")

# ---------------------------------------------------------------------
# 5. Save comparison table
# ---------------------------------------------------------------------
results_df = pd.DataFrame(results).set_index("Model").round(4)
results_df.to_csv("model/metrics_comparison.csv")
print("\n=== Model Comparison ===")
print(results_df)

meta = {
    "target": TARGET,
    "numeric_columns": NUM_COLS,
    "categorical_columns": [],
    "all_feature_columns": NUM_COLS,
}
with open("model/feature_metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\nDone. Models, test_data.csv, and metrics_comparison.csv are ready.")
