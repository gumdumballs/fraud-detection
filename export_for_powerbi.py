"""Score every transaction with the trained model and export a CSV for Power BI.

Run after train.py:  python export_for_powerbi.py
Output: powerbi_transactions.csv
"""
import joblib
import numpy as np
import pandas as pd
import shap

bundle = joblib.load("model.joblib")
model, threshold, FEATURES = bundle["model"], bundle["threshold"], bundle["features"]

df = pd.read_csv("transactions.csv")
n = len(df)

# Synthetic calendar: spread rows (already in time order) over 90 days and
# combine with the 'hour' column, so Power BI has real date/time fields.
start = pd.Timestamp("2026-07-01")
day = (np.arange(n) * 90 // n).astype(int)
df["timestamp"] = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(df["hour"], unit="h")
df["tx_id"] = np.arange(1, n + 1)

# Model outputs
df["risk_score"] = model.predict_proba(df[FEATURES])[:, 1].round(4)
df["decision"] = np.where(df["risk_score"] >= threshold, "Flagged", "Allowed")

# Top reason per transaction (feature that pushed the score up the most)
shap_vals = shap.TreeExplainer(model).shap_values(df[FEATURES])
df["top_reason"] = np.array(FEATURES)[shap_vals.argmax(axis=1)]

# Mark which rows the model trained on. Judge model performance on 'Test' only.
cut = int(n * 0.8)
df["dataset"] = np.where(np.arange(n) < cut, "Train", "Test")

# Friendly labels for charts
df["actual"] = np.where(df["is_fraud"] == 1, "Fraud", "Legit")
df["amount_band"] = pd.cut(df["amount"], [0, 50, 200, 1000, np.inf],
                           labels=["<RM50", "RM50-200", "RM200-1000", ">RM1000"]).astype(str)

cols = ["tx_id", "timestamp", "sender", "receiver", "amount", "amount_band",
        "hour", "account_age_days", "new_device", "new_payee", "tx_last_hour",
        "actual", "risk_score", "decision", "top_reason", "dataset"]
df[cols].to_csv("powerbi_transactions.csv", index=False)

t = df[df["dataset"] == "Test"]
print(f"Exported {len(df):,} rows. Threshold {threshold:.3f}")
print(pd.crosstab(t["actual"], t["decision"]))
