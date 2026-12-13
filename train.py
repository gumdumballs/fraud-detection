"""Stage 1: train and evaluate the baseline fraud model.

Run generate_data.py first, then: python train.py
Saves model.joblib (model + chosen threshold + feature list).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score)
from xgboost import XGBClassifier

# Behavioural features only. sender/receiver IDs are NOT used: the model must
# learn patterns that generalise to new accounts, not memorise account numbers.
FEATURES = ["amount", "hour", "account_age_days",
            "new_device", "new_payee", "tx_last_hour"]

df = pd.read_csv("transactions.csv")

# Time-ordered split: train on the first 80%, test on the last 20%.
# Row order stands in for time here. In real data, always split by date so you
# never train on the future (a random split leaks and looks better than reality).
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
X_train, y_train = train[FEATURES], train["is_fraud"]
X_test, y_test = test[FEATURES], test["is_fraud"]

# scale_pos_weight tells XGBoost that each fraud row matters ~ (legit/fraud) times more.
weight = (y_train == 0).sum() / (y_train == 1).sum()
model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                      scale_pos_weight=weight, eval_metric="aucpr",
                      random_state=42)
model.fit(X_train, y_train)

scores = model.predict_proba(X_test)[:, 1]

# Metric 1: PR-AUC. Compare against the "no skill" line = fraud rate in test set.
print(f"Test fraud rate (no-skill PR-AUC): {y_test.mean():.3f}")
print(f"PR-AUC: {average_precision_score(y_test, scores):.3f}\n")

# Metric 2: choose a threshold. Here: the highest-recall point that keeps
# precision >= 90% (i.e. at most ~1 in 10 alerts is a false alarm).
# The threshold is chosen on the TRAIN set's held-out tail, not the test set, so
# the test numbers stay honest.
val_cut = int(len(train) * 0.8)
val = train.iloc[val_cut:]
val_scores = model.predict_proba(val[FEATURES])[:, 1]
prec, rec, thr = precision_recall_curve(val["is_fraud"], val_scores)
ok = np.where(prec[:-1] >= 0.90)[0]
threshold = float(thr[ok[np.argmax(rec[:-1][ok])]]) if len(ok) else 0.5
print(f"Chosen threshold: {threshold:.3f}")

pred = (scores >= threshold).astype(int)
print(f"Precision: {precision_score(y_test, pred):.3f}")
print(f"Recall:    {recall_score(y_test, pred):.3f}")
print(f"Flagged {pred.sum()} of {len(y_test)} test transactions "
      f"({y_test.sum()} real frauds)\n")

# Which features does the model rely on?
imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("Feature importance:\n", imp.round(3))

joblib.dump({"model": model, "threshold": threshold, "features": FEATURES},
            "model.joblib")
print("\nSaved model.joblib")
