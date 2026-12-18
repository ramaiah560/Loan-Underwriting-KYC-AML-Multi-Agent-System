"""Optional: replace the scorecard with an XGBoost PD model trained on Lending Club.

    pip install xgboost scikit-learn pandas shap joblib
    # download accepted_2007_to_2018Q4.csv from Kaggle (Lending Club) into data/
    python ml/train_credit_model.py data/accepted_2007_to_2018Q4.csv

Saves ml/credit_model.joblib. Then set CREDIT_MODEL=xgboost so
credit_risk_agent uses predict_proba and SHAP top-3 factors.
"""
from __future__ import annotations

import sys
from pathlib import Path

FEATURES = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length_num",
    "inq_last_6mths",
    "delinq_2yrs",
    "term_months",
]


def load(path: str):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(
        path,
        low_memory=False,
        usecols=[
            "loan_amnt",
            "annual_inc",
            "dti",
            "fico_range_low",
            "emp_length",
            "inq_last_6mths",
            "delinq_2yrs",
            "term",
            "loan_status",
        ],
    )
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    df["target"] = (df["loan_status"] == "Charged Off").astype(int)
    extracted_emp = df["emp_length"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    df["emp_length_num"] = np.where(df["emp_length"].eq("< 1 year"), 0.0, extracted_emp.fillna(0.0))
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    df["dti"] = pd.to_numeric(df["dti"], errors="coerce") / 100.0
    return df.dropna(subset=FEATURES)


def top_shap_factors(model, X, features: list[str], top_k: int = 3) -> list[list[dict]]:
    """Compute top-k SHAP feature contributions per row in X."""
    import numpy as np
    import shap

    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(X)
    if isinstance(vals, list):
        vals = vals[1] if len(vals) > 1 else vals[0]
    arr = np.asarray(vals)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    out: list[list[dict]] = []
    for row in arr:
        ranked = sorted(zip(features, row), key=lambda kv: abs(float(kv[1])), reverse=True)[:top_k]
        out.append([{"feature": f, "contribution": round(float(v), 4)} for f, v in ranked])
    return out


def train_and_save(csv_path: str, out_path: str = "ml/credit_model.joblib") -> dict:
    import joblib
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier

    df = load(csv_path)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FEATURES], df["target"], test_size=0.2, stratify=df["target"], random_state=42
    )
    model = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, eval_metric="auc")
    model.fit(X_tr, y_tr)
    auc = round(float(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])), 4)
    print("test AUC:", auc)

    sample_factors = top_shap_factors(model, X_te.iloc[:100], FEATURES, top_k=3)
    bundle = {
        "model": model,
        "features": FEATURES,
        "test_auc": auc,
        "sample_top_factors": sample_factors,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return bundle


if __name__ == "__main__":
    train_and_save(sys.argv[1])
