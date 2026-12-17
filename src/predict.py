"""Score customers with the saved churn model.

Usage (from the project root):
    python src/predict.py data/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Return churn probability and a churn flag for each row."""
    bundle = joblib.load(MODEL_PATH)
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    proba = bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]
    out = pd.DataFrame({
        "churn_probability": proba.round(4),
        "will_churn": (proba >= bundle["threshold"]).astype(int),
    }, index=df.index)
    if "customerID" in df.columns:
        out.insert(0, "customerID", df["customerID"])
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python src/predict.py <customers.csv>")
    result = predict(pd.read_csv(sys.argv[1]))
    print(result.head(10).to_string(index=False))
    print(f"\nPredicted to churn: {result['will_churn'].sum()} of {len(result)}")