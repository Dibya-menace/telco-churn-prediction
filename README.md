# Telco Customer Churn Prediction

A machine learning project that predicts which telecom customers are likely to leave, so the business can target retention offers before they churn.

## Problem

Acquiring a new customer costs much more than keeping an existing one. This project builds a classifier that scores each customer's probability of churning, and identifies the factors that drive churn.

## Dataset

- **Source:** Telco Customer Churn dataset (IBM sample data, available on Kaggle)
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes/No). About 26.5% of customers churned, so the classes are imbalanced.
- **Features:** demographics (senior citizen, partner, dependents), account details (tenure, contract, payment method, billing), services (phone, internet, security, support, streaming) and charges (monthly, total).

## Approach

1. **Cleaning:** `TotalCharges` was stored as text because 11 rows were blank. These are new customers with tenure 0, so they were filled with 0.
2. **EDA:** churn rate by every categorical feature, numeric distributions, tenure groups and correlations.
3. **Preprocessing:** scaling for numeric features and one-hot encoding for categorical features, built inside a scikit-learn `Pipeline` so cross-validation has no data leakage.
4. **Imbalance handling:** class weights (`class_weight="balanced"`, `scale_pos_weight` for XGBoost) with a stratified 80/20 train/test split.
5. **Modeling:** Logistic Regression, Random Forest and XGBoost, compared with 5-fold cross-validated ROC-AUC.
6. **Tuning:** randomized search on XGBoost (20 iterations, 3-fold CV, ROC-AUC).
7. **Threshold selection:** the decision threshold was chosen from the precision-recall curve instead of using the default 0.5.
8. **Explainability:** XGBoost feature importance and SHAP values.

## Results

Test set (1,409 customers), default 0.5 threshold:

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
|---------------------|----------|-----------|--------|-------|---------|
| Logistic Regression | 0.738    | 0.504     | 0.783  | 0.614 | 0.842   |
| Random Forest       | 0.751    | 0.520     | 0.797  | 0.629 | 0.843   |
| XGBoost             | 0.754    | 0.525     | 0.767  | 0.623 | 0.842   |

Final model: tuned XGBoost with the decision threshold (0.58) chosen from cross-validation on the training set, so the test set stays unseen.

| Metric (churn class) | Value |
|----------------------|-------|
| ROC-AUC              | 0.848 |
| Recall               | 0.73  |
| Precision            | 0.56  |
| F1                   | 0.64  |

The final model catches about 3 in 4 customers who actually churn.

## Key findings

- **Contract type is the strongest signal.** Month-to-month customers churn at 43%, against 11% on one-year and 3% on two-year contracts.
- **New customers are at the highest risk.** Churn is 47% in the first 12 months and falls to under 10% after four years.
- **Fiber optic customers churn at 42%,** against 19% for DSL.
- **Electronic check payers churn at 45%,** against 15 to 19% for other payment methods.
- **Support add-ons matter.** Customers without online security or tech support churn at about 42%, against about 15% for those who have them.

## Business recommendations

- Offer discounts or incentives to move month-to-month customers onto annual contracts.
- Run onboarding and check-in campaigns for customers in their first year.
- Bundle online security and tech support with internet plans.
- Investigate the quality and pricing of the fiber optic service.
- Encourage automatic payment methods over electronic checks.

## Project structure

```
telco-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── models/
│   └── churn_model.joblib
├── src/
│   ├── train.py
│   └── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```cmd
git clone https://github.com/Dibya-menace/telco-churn-prediction.git
cd telco-churn-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Explore the analysis in the notebook:

```cmd
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

Or train and use the model from the command line:

```cmd
python src/train.py
python src/predict.py data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

`train.py` saves the model to `models/churn_model.joblib`. `predict.py` scores a CSV of customers and prints each churn probability.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn

## Limitations and next steps

- The data is a single snapshot with no time dimension, so it cannot model how behavior changes over time.
- There is no cost data, so the threshold was chosen on F1 and not on the real cost of a retention offer versus a lost customer.
- Next step: add a Streamlit app for live predictions.

## Author

Dibyajyoti Dutta
