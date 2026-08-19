# Cervical Cancer Risk Prediction — Classification Models & Streamlit Demo

**BITS Pilani WILP — M.Tech (AIML/DSE) — Machine Learning — Assignment 2**

---

## a. Problem Statement

Cervical cancer screening (via biopsy) is the definitive way to confirm
disease, but it is invasive and not something every patient can be sent for.
The goal of this project is to build and compare multiple **binary
classification models** that predict whether a patient's biopsy result would
be positive (`Biopsy = 1`) or negative (`Biopsy = 0`), using only
non-invasive risk-factor data (demographics, sexual and reproductive history,
smoking habits, contraceptive use, and prior STD history). A reliable model
could help clinicians prioritize which patients most need further invasive
testing.

## b. Dataset Description

- **Dataset:** Cervical Cancer (Risk Factors) Data Set
- **Source:** UCI Machine Learning Repository, also mirrored on Kaggle
  (`https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors`,
  Kaggle: *"Cervical Cancer Risk Classification"*).
- **Type:** Binary classification (`Biopsy`: 1 = positive, 0 = negative)
- **Instances:** 858 patient records (meets the ≥500 instance requirement)
- **Features used:** 26 predictive risk-factor features after removing:
  - 7 *diagnosis/other-screening-test* columns (`Hinselmann`, `Schiller`,
    `Citology`, `Dx`, `Dx:Cancer`, `Dx:CIN`, `Dx:HPV`) — these are alternative
    tests for the *same* condition as the target and would leak the answer
    if kept as features.
  - 2 columns that are >90% missing (`STDs: Time since first/last diagnosis`)
    and unreliable to impute.
  This leaves 26 features (well above the ≥12 requirement), including `Age`,
  `Number of sexual partners`, `First sexual intercourse`,
  `Num of pregnancies`, `Smokes`/`Smokes (years)`/`Smokes (packs/year)`,
  `Hormonal Contraceptives` (+ years), `IUD` (+ years), and 10 individual
  STD-type indicator columns.
- **Missing values:** Several columns have 105–117 missing entries (patients
  who declined to answer); these are **median-imputed** inside the modeling
  pipeline (fit on the training split only, to avoid data leakage into test).
- **Class balance:** 803 negative (93.6%) vs 55 positive (6.4%) — a **heavily
  imbalanced**, realistic medical screening dataset, since true positives are
  naturally rare in a general screening population.
- **Train/test split:** 80% / 20%, stratified on the target, `random_state=42`.
  The 20% held-out split (172 rows) is exported as `test_data.csv` and is the
  file used both for reporting metrics below and for the Streamlit app demo.

## c. GitHub Repository Link

> **TODO:** `https://github.com/<your-username>/<your-repo-name>`
> *(Fill this in after you push the project — see submission steps.)*

## d. Models Used

All 5 models were trained on the **same** preprocessed dataset (missing
values median-imputed, all numeric features standardized) using the same
80/20 stratified train/test split, so results are directly comparable. Given
the severe class imbalance, `class_weight="balanced"` was used for Logistic
Regression, Decision Tree, and Random Forest (kNN and Gaussian Naive Bayes
have no direct equivalent).

### Comparison Table (on the held-out test split, `test_data.csv`)

| ML Model Name              | Accuracy | AUC    | Precision | Recall | F1     | MCC     |
|-----------------------------|:--------:|:------:|:---------:|:------:|:------:|:-------:|
| Logistic Regression         | 0.7442   | 0.5788 | 0.0976    | 0.3636 | 0.1538 | 0.0768  |
| Decision Tree                | 0.8953   | 0.5641 | 0.1818    | 0.1818 | 0.1818 | 0.1259  |
| kNN                          | 0.9244   | 0.7301 | 0.0000    | 0.0000 | 0.0000 | -0.0284 |
| Naive Bayes                  | 0.0988   | 0.5186 | 0.0663    | 1.0000 | 0.1243 | 0.0497  |
| Random Forest (Ensemble)    | 0.9302   | 0.7089 | 0.3333    | 0.0909 | 0.1429 | 0.1467  |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | With `class_weight="balanced"`, it trades a lot of accuracy (0.74) for the second-best recall (0.36) — it is more willing to flag positive cases than most other models, but at a low precision (0.10), meaning many false alarms per true positive caught. |
| Decision Tree | Middling on every metric (Accuracy 0.90, Recall 0.18, MCC 0.13). Balanced class weighting helps it split on the minority class somewhat, but a single tree on only ~55 positive training examples is prone to unstable, high-variance splits. |
| kNN | Highest raw accuracy tied with Random Forest (0.92) but **completely fails on the minority class** (Precision/Recall/F1 all 0.0, negative MCC) — distance-based majority voting is overwhelmed by the 93.6% negative class, so it never predicts "positive" at the default threshold. Notably it still has the *highest AUC* (0.73), showing it ranks positive cases reasonably well by probability — the accuracy/precision/recall numbers reflect a miscalibrated decision threshold rather than a lack of signal. |
| Naive Bayes | The opposite extreme: catches every single true positive (Recall = 1.0) but at the cost of the lowest accuracy by far (0.099) — the (violated) feature-independence assumption combined with imbalance makes it flag almost everyone as high-risk. Useful only if missing a true positive is far costlier than a false alarm. |
| Random Forest (Ensemble) | Best overall balance: highest MCC (0.147), best precision (0.33) of all 5 models, and second-highest AUC (0.71). Averaging many trees reduces the single Decision Tree's variance and gives the most *reliable* — if still imperfect — positive-class predictions. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** — it has the highest MCC (the most reliable single metric for a severely imbalanced binary problem, since it uses all four confusion-matrix cells) and the best precision, giving the most trustworthy positive predictions without either of the failure modes seen in kNN (never predicts positive) or Naive Bayes (always predicts positive). *Note: overall performance across all models is modest — with only 55 positive cases in the full dataset (44 in training), this is a genuinely hard, data-scarce, highly imbalanced problem. Techniques like SMOTE oversampling, cost-sensitive thresholds, or collecting more positive cases would likely help more than further algorithm tuning.* |

---

## Repository Structure

```
project-folder/
│-- app.py                     # Streamlit app (entry point)
│-- requirements.txt           # Python dependencies
│-- README.md                  # This file
│-- test_data.csv              # Held-out test split (used by the app)
│-- .streamlit/config.toml     # Custom app theme
│-- data/
│   └── cervical_cancer_risk_factors_full.csv  # Full raw dataset
│-- model/
│   │-- train_models.py        # Script that trains all 5 models & saves them
│   │-- logistic_regression.pkl
│   │-- decision_tree.pkl
│   │-- knn.pkl
│   │-- naive_bayes.pkl
│   │-- random_forest_ensemble.pkl
│   │-- metrics_comparison.csv # Metrics table (source for README table above)
│   └-- feature_metadata.json  # Column schema used by the Streamlit app
```

## How to Run Locally

```bash
pip install -r requirements.txt
python model/train_models.py     # optional: re-trains models from scratch
streamlit run app.py
```

## Streamlit App Features

1. **Dataset upload (CSV)** — upload `test_data.csv` (or any file with the
   same columns) to run live predictions/metrics.
2. **Model selection dropdown** — choose any of the 5 trained models.
3. **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC,
   shown as metric cards, computed live on the uploaded data, alongside the
   original test-split metrics for reference.
4. **Confusion matrix & classification report** — visual confusion matrix
   heatmap plus a full per-class classification report.

## Live App

> **TODO:** `https://<your-app-name>.streamlit.app`
> *(Fill this in after deploying to Streamlit Community Cloud.)*
