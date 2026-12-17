"""Train the Telco churn model and save it to models/churn_model.joblib.

Usage (from the project root):
    python src/train.py
    python src/train.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --out models/churn_model.joblib
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (classification_report, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_PASSTHROUGH = ["SeniorCitizen"]

# Best parameters found by RandomizedSearchCV in the notebook
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.01,
    "subsample": 0.7,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
}


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load the CSV and apply the same cleaning as the notebook."""
    df = pd.read_csv(path)
    # TotalCharges has blank strings for brand-new customers (tenure 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df.drop(columns=["customerID"])


def build_pipeline(feature_columns, scale_pos_weight: float) -> Pipeline:
    categorical = [c for c in feature_columns
                   if c not in NUMERIC_FEATURES + BINARY_PASSTHROUGH]
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical),
        ("bin", "passthrough", BINARY_PASSTHROUGH),
    ])
    model = XGBClassifier(
        **XGB_PARAMS,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("prep", preprocess), ("model", model)])


def choose_threshold(pipeline: Pipeline, X_train, y_train) -> float:
    """Pick the F1-maximising threshold from out-of-fold predictions on the
    training set, so the test set stays untouched for the final evaluation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[np.argmax(f1[:-1])])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn model")
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "churn_model.joblib")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    df = load_and_clean(args.data)
    X, y = df.drop(columns="Churn"), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}  Churn rate: {y.mean():.3f}")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pipeline = build_pipeline(X.columns, scale_pos_weight)

    print("Choosing threshold with cross-validation on the training set...")
    threshold = choose_threshold(pipeline, X_train, y_train)

    print("Fitting final model...")
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "threshold": round(threshold, 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1_churn": round(float(f1_score(y_test, pred)), 4),
    }
    print(f"\nThreshold: {threshold:.3f}")
    print(classification_report(y_test, pred, target_names=["Stayed", "Churned"]))
    print("Test ROC-AUC:", metrics["roc_auc"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": threshold,
                 "features": list(X.columns)}, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {args.out}")


if __name__ == "__main__":
    main()