"""
Streamlit App - Cervical Cancer Risk Classification Demo
-----------------------------------------------------------
Upload the provided test_data.csv (or your own file with the same
columns), pick a model, and see its evaluation metrics, confusion
matrix, and classification report computed live on your data.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.set_page_config(
    page_title="Cervical Cancer Risk — Classifier Demo",
    page_icon="🩺",
    layout="wide",
)

# ---------------------------------------------------------------------
# Light visual polish: custom CSS on top of the theme in .streamlit/config.toml
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main > div {padding-top: 1.5rem;}
    h1, h2, h3 {color: #0E7C7B;}
    div[data-testid="stMetric"] {
        background-color: #F0F7F7;
        border: 1px solid #D5E8E8;
        border-radius: 10px;
        padding: 12px 8px;
    }
    div[data-testid="stMetricLabel"] {color: #1A2E35;}
    .stTabs [data-baseweb="tab-list"] {gap: 4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_FILES = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "kNN": "model/knn.pkl",
    "Naive Bayes": "model/naive_bayes.pkl",
    "Random Forest (Ensemble)": "model/random_forest_ensemble.pkl",
}

TARGET = "Biopsy"


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_metadata():
    with open("model/feature_metadata.json") as f:
        return json.load(f)


@st.cache_data
def load_reference_metrics():
    return pd.read_csv("model/metrics_comparison.csv", index_col=0)


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🩺 Cervical Cancer Risk — Classification Model Demo")
st.markdown(
    """
This app demonstrates **5 classification models** trained on the
**UCI Cervical Cancer (Risk Factors)** dataset (binary target: `Biopsy` = 1/0,
a positive/negative biopsy result).

Upload the provided `test_data.csv` (held-out test split, not seen during training)
to see live predictions, evaluation metrics, and the confusion matrix for each model.
"""
)
st.caption(
    "⚠️ Educational demo only — not a medical diagnostic tool. "
    "Predictions are based on a small public research dataset."
)

meta = load_metadata()
ref_metrics = load_reference_metrics()

# ----------------------------------------------------------------------
# a. Dataset upload (CSV) - test data only, per free-tier constraints
# ----------------------------------------------------------------------
st.header("1️⃣ Upload test data (CSV)")
uploaded_file = st.file_uploader(
    "Upload test_data.csv (must include the true 'Biopsy' column and the "
    "original feature columns)",
    type=["csv"],
)

use_sample = False
if uploaded_file is None:
    use_sample = st.checkbox("No file? Use the bundled sample test_data.csv", value=True)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.success(f"Loaded uploaded file with shape {data.shape}")
elif use_sample:
    data = pd.read_csv("test_data.csv")
    st.info(f"Using bundled sample test_data.csv with shape {data.shape}")
else:
    st.warning("Please upload a CSV file to continue.")
    st.stop()

missing_cols = [c for c in meta["all_feature_columns"] if c not in data.columns]
if missing_cols:
    st.error(f"Uploaded file is missing required columns: {missing_cols}")
    st.stop()

with st.expander("🔍 Preview uploaded data"):
    st.dataframe(data.head(10), use_container_width=True)

has_labels = TARGET in data.columns

# ----------------------------------------------------------------------
# b. Model selection dropdown
# ----------------------------------------------------------------------
st.header("2️⃣ Select a model")
model_name = st.selectbox("Choose a classification model", list(MODEL_FILES.keys()))
model = load_model(MODEL_FILES[model_name])

X = data[meta["all_feature_columns"]]
y_pred = model.predict(X)
y_proba = model.predict_proba(X)[:, 1]

result_df = data.copy()
result_df["Predicted_Biopsy"] = y_pred
result_df["Risk_Probability"] = np.round(y_proba, 4)

st.subheader("Predictions")
st.dataframe(
    result_df.head(20).style.background_gradient(
        subset=["Risk_Probability"], cmap="BuGn"
    ),
    use_container_width=True,
)

# ----------------------------------------------------------------------
# c. Display of evaluation metrics
# ----------------------------------------------------------------------
st.header("3️⃣ Evaluation metrics")

if has_labels:
    y_true = data[TARGET].astype(int).values
    live_metrics = compute_metrics(y_true, y_pred, y_proba)

    st.subheader(f"{model_name} — on your uploaded data")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    for col, (label, value) in zip(
        [m1, m2, m3, m4, m5, m6], live_metrics.items()
    ):
        col.metric(label, f"{value:.3f}")

    with st.expander(f"Compare to {model_name}'s original training-time test split"):
        st.table(ref_metrics.loc[[model_name]].T.rename(columns={model_name: "Score"}))

    st.subheader("📊 Comparison across all 5 models (original test split)")
    st.dataframe(
        ref_metrics.style.highlight_max(axis=0, color="#BEE3DB"),
        use_container_width=True,
    )
else:
    st.warning(
        "Uploaded file has no 'Biopsy' ground-truth column, so metrics "
        "cannot be computed — showing predictions only."
    )

# ----------------------------------------------------------------------
# d. Confusion matrix / classification report
# ----------------------------------------------------------------------
st.header("4️⃣ Confusion matrix & classification report")

if has_labels:
    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="BuGn",
            xticklabels=["No", "Yes"],
            yticklabels=["No", "Yes"],
            ax=ax,
            cbar=False,
            linewidths=0.5,
            linecolor="white",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {model_name}")
        st.pyplot(fig)

    with c2:
        report = classification_report(
            y_true, y_pred, target_names=["No", "Yes"], output_dict=True, zero_division=0
        )
        st.subheader("Classification Report")
        st.dataframe(
            pd.DataFrame(report).transpose().round(3),
            use_container_width=True,
        )
else:
    st.info("Confusion matrix and classification report require ground-truth labels.")
st.markdown("---")
st.caption(
    "Built for BITS Pilani WILP M.Tech (AIML/DSE) — Machine Learning, Assignment 2."
)