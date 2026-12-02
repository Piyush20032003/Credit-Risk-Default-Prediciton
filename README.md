# Credit Risk Prediction (Loan Default Classification)

An end-to-end machine learning project that predicts whether a loan applicant will **default** on their loan. It compares a Logistic Regression baseline with a tuned XGBoost model, handles class imbalance, calibrates the predicted probabilities, and explains predictions with SHAP.

---

## Results at a glance

Held-out test set (6,305 applicants, 20% stratified split):

| Model | Accuracy | Precision (default) | Recall (default) | F1 (default) |
|---|---|---|---|---|
| Logistic Regression (baseline, balanced class weights) | 0.82 | 0.56 | 0.79 | 0.65 |
| **XGBoost (tuned with RandomizedSearchCV)** | **0.92** | **0.85** | **0.80** | **0.82** |

5-fold stratified cross-validation on the training set:

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.871 | 0.812 | 0.545 | 0.778 | 0.641 |
| XGBoost | 0.939 | 0.910 | 0.798 | 0.786 | 0.791 |

The tuned XGBoost model reached a cross-validated **average precision of 0.90**. On the test set it produced **198 false positives** (safe applicants flagged as risky) and **279 false negatives** (defaulters it missed).

---

## Dataset

- **File:** `credit_risk_dataset.csv` ([Credit Risk Dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset))
- **Size:** 32,581 rows × 12 columns
- **Target:** `loan_status` (1 = default, 0 = repaid)
- **Class balance:** 25,473 repaid vs 7,108 defaulted (about 22% defaults), so the data is imbalanced

| Feature | Description |
|---|---|
| `person_age` | Applicant's age |
| `person_income` | Annual income |
| `person_home_ownership` | RENT / OWN / MORTGAGE / OTHER |
| `person_emp_length` | Employment length in years |
| `loan_intent` | Purpose of the loan (EDUCATION, MEDICAL, PERSONAL, …) |
| `loan_grade` | Loan grade (A–G) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate |
| `loan_percent_income` | Loan amount as a share of income |
| `cb_person_default_on_file` | Has the applicant defaulted before (Y/N) |
| `cb_person_cred_hist_length` | Length of credit history in years |

Missing values: `person_emp_length` (895) and `loan_int_rate` (3,116).

---

## Project workflow

1. **Exploratory data analysis:** shape and dtypes, missing values, target balance, box plots for outliers, correlation heatmap.
2. **Data validation and cleaning:**
   - removed 165 duplicate rows
   - kept ages between 18 and 100 (the raw data has ages up to 144)
   - removed rows where employment length exceeds age or is above 60 years
   - removed non-positive loan amounts
3. **Train/test split:** 80/20, stratified on the target.
4. **Class imbalance:**
   - `class_weight="balanced"` for Logistic Regression
   - `scale_pos_weight ≈ 3.63` (negatives ÷ positives) for XGBoost
5. **Preprocessing with `Pipeline` + `ColumnTransformer`:**
   - Logistic Regression: median imputation + `StandardScaler` for numeric columns; constant imputation + one-hot encoding for categorical columns
   - XGBoost: same steps without scaling, since tree models don't need it
6. **Stratified 5-fold cross-validation** for both models (ROC-AUC, accuracy, precision, recall, F1).
7. **Baseline model:** Logistic Regression.
8. **Hyperparameter tuning:** `RandomizedSearchCV` over 150 XGBoost candidates (750 fits), optimizing average precision.

   Best parameters found:
   ```
   n_estimators=318, max_depth=7, learning_rate≈0.083, subsample≈0.87,
   colsample_bytree≈0.82, min_child_weight=3, gamma≈1.99
   ```
9. **Model comparison:** metrics, classification reports, confusion matrices and precision-recall curves.
10. **Threshold optimization:** searches the precision-recall curve for the cut-off that maximizes F1.
11. **Probability calibration:** `CalibratedClassifierCV` (Platt / sigmoid scaling) with a calibration curve comparing calibrated and uncalibrated probabilities.
12. **Explainability with SHAP:**
    - global: a summary plot of which features drive default risk overall
    - local: a waterfall plot explaining the prediction for a single applicant
13. **Error analysis:** looks at false positives vs false negatives.
14. **Model export:** the calibrated model and chosen threshold are saved with `joblib`.

---

## Repository structure

```
.
├── Credit_Risk.ipynb          # Full notebook: EDA → modelling → explainability
├── credit_risk_dataset.csv    # Dataset (download from Kaggle)
├── credit_risk_model.pkl      # Saved calibrated XGBoost pipeline (generated)
├── best_threshold.pkl         # Saved decision threshold (generated)
├── requirements.txt
└── README.md
```

---

## Getting started

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/credit-risk-ml.git
cd credit-risk-ml

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Put credit_risk_dataset.csv in the project root, then launch Jupyter
jupyter notebook Credit_Risk.ipynb
```

**requirements.txt**
```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
scipy
shap
joblib
jupyter
```

---

## Using the saved model

```python
import joblib
import pandas as pd

model = joblib.load("credit_risk_model.pkl")

applicant = pd.DataFrame([{
    "person_age": 28,
    "person_income": 52000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.19,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5,
}])

prob_default = model.predict_proba(applicant)[:, 1][0]
print(f"Probability of default: {prob_default:.2%}")
```

The pipeline includes all the preprocessing, so raw applicant data can go straight in.

---

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Matplotlib · Seaborn · joblib

---

## Future improvements

- Fix the F1-based threshold search and tune the threshold on a validation split, then weigh the cost of a missed defaulter against a wrongly rejected applicant
- Compare isotonic and sigmoid calibration, and report the Brier score
- Try LightGBM / CatBoost and SMOTE-style resampling
- Serve the model with a simple API (FastAPI) or demo app (Streamlit)
