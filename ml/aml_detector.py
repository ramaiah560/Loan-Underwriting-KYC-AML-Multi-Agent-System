"""Optional: train an IsolationForest AML anomaly detector on PaySim transactions.

    pip install scikit-learn pandas numpy joblib
    # download PS_20174392719_1491204439457_log.csv from Kaggle (PaySim) into data/
    python ml/aml_detector.py data/PS_20174392719_1491204439457_log.csv

Saves ml/aml_model.joblib. Then set AML_MODEL=iforest so agents.aml_agent
adds flag `anomaly_score_high` when an account scores in the top 1%.
"""
from __future__ import annotations

import statistics
import sys
from datetime import date
from pathlib import Path

AML_FEATURES = [
    "amount_zscore",
    "cash_in_out_ratio",
    "transfers_24h",
    "balance_drain_ratio",
]


def compute_account_features(txns: list[dict]) -> dict[str, float]:
    """Compute the 4 account-level AML features from a list of loan_agent transactions."""
    if not txns:
        return {f: 0.0 for f in AML_FEATURES}

    amounts = [float(t.get("amount", 0.0)) for t in txns]
    if len(amounts) >= 2:
        mean_amt = statistics.mean(amounts)
        std_amt = statistics.pstdev(amounts)
        amount_zscore = max((abs(a - mean_amt) / std_amt) for a in amounts) if std_amt > 0 else 0.0
    else:
        amount_zscore = 0.0

    cash_in = sum(float(t.get("amount", 0.0)) for t in txns if t.get("channel") == "cash" and t.get("type") == "credit")
    cash_out = sum(float(t.get("amount", 0.0)) for t in txns if t.get("channel") == "cash" and t.get("type") == "debit")
    cash_in_out_ratio = cash_in / (cash_out + 1.0)

    debit_dates = sorted(date.fromisoformat(t["date"]) for t in txns if t.get("type") == "debit" and t.get("date"))
    transfers_24h = 0
    left = 0
    for right, d in enumerate(debit_dates):
        while (d - debit_dates[left]).days > 1:
            left += 1
        transfers_24h = max(transfers_24h, right - left + 1)

    total_credits = sum(float(t.get("amount", 0.0)) for t in txns if t.get("type") == "credit")
    max_debit = max((float(t.get("amount", 0.0)) for t in txns if t.get("type") == "debit"), default=0.0)
    balance_drain_ratio = max_debit / max(total_credits, 1.0)

    return {
        "amount_zscore": float(amount_zscore),
        "cash_in_out_ratio": float(cash_in_out_ratio),
        "transfers_24h": float(transfers_24h),
        "balance_drain_ratio": float(balance_drain_ratio),
    }


def load_paysim(path: str):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(
        path,
        usecols=["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "isFraud"],
    )
    global_mean = float(df["amount"].mean())
    global_std = float(df["amount"].std()) or 1.0
    df["zscore"] = (df["amount"] - global_mean).abs() / global_std
    df["cash_in_amt"] = np.where(df["type"] == "CASH_IN", df["amount"], 0.0)
    df["cash_out_amt"] = np.where(df["type"] == "CASH_OUT", df["amount"], 0.0)
    df["is_transfer"] = df["type"].isin(["TRANSFER", "CASH_OUT"]).astype(int)
    df["drain"] = np.where(
        df["oldbalanceOrg"] > 0,
        (df["oldbalanceOrg"] - df["newbalanceOrig"]).clip(lower=0.0) / df["oldbalanceOrg"],
        0.0,
    )

    # Aggregate per source account (sort=False keeps 6.3M-group aggregation fast)
    df["day"] = df["step"] // 24
    daily_transfers = df.groupby(["nameOrig", "day"], sort=False)["is_transfer"].sum()
    max_transfers_24h = daily_transfers.groupby(level=0, sort=False).max()

    grouped = df.groupby("nameOrig", sort=False, as_index=False).agg(
        amount_zscore=("zscore", "max"),
        cash_in=("cash_in_amt", "sum"),
        cash_out=("cash_out_amt", "sum"),
        balance_drain_ratio=("drain", "max"),
        isFraud=("isFraud", "max"),
    )
    grouped["transfers_24h"] = grouped["nameOrig"].map(max_transfers_24h).astype(float)
    grouped["cash_in_out_ratio"] = grouped["cash_in"] / (grouped["cash_out"] + 1.0)
    return grouped[["nameOrig", *AML_FEATURES, "isFraud"]]


def train_and_save(csv_path: str, out_path: str = "ml/aml_model.joblib") -> dict:
    import joblib
    import numpy as np
    from sklearn.ensemble import IsolationForest

    acct_df = load_paysim(csv_path)
    X = acct_df[AML_FEATURES].to_numpy(dtype=float)
    y = acct_df["isFraud"].to_numpy(dtype=int)

    model = IsolationForest(contamination=0.01, random_state=42, n_jobs=1)
    model.fit(X)
    scores = -model.score_samples(X)  # higher = more anomalous
    threshold = float(np.quantile(scores, 0.99))

    preds = (scores >= threshold).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    print(f"top 1% precision={precision:.4f} recall={recall:.4f} threshold={threshold:.4f}")

    bundle = {
        "model": model,
        "features": AML_FEATURES,
        "threshold": threshold,
        "precision_top_1pct": round(precision, 4),
        "recall_top_1pct": round(recall, 4),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return bundle


if __name__ == "__main__":
    train_and_save(sys.argv[1])
