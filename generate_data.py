"""Synthetic fraud data generator for the fraud-detection project.

Creates transactions.csv (features + label) and mules.csv (ground-truth mule accounts).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # fixed seed -> reproducible results

N_TX = 100_000       # number of transactions
N_ACC = 2_000        # number of accounts
N_MULES = 30         # accounts used to receive stolen money
FRAUD_RATE = 0.01    # 1% fraud (real life is lower; this keeps training easy)


def generate():
    accounts = np.arange(N_ACC)
    mules = rng.choice(accounts, N_MULES, replace=False)
    account_age = rng.integers(1, 3000, N_ACC)  # days since opened

    # Decide which transactions are fraud
    is_fraud = rng.random(N_TX) < FRAUD_RATE
    n_fraud = is_fraud.sum()
    n_legit = N_TX - n_fraud

    # Who sends / receives. Fraud money always lands in a mule account.
    sender = rng.choice(accounts, N_TX)
    receiver = rng.choice(accounts, N_TX)
    receiver[is_fraud] = rng.choice(mules, n_fraud)
    same = sender == receiver
    receiver[same] = (receiver[same] + 1) % N_ACC

    # Amount (RM): legit is small, fraud is usually larger
    amount = np.empty(N_TX)
    amount[~is_fraud] = rng.lognormal(3.5, 1.0, n_legit)   # median ~RM33
    amount[is_fraud] = rng.lognormal(6.0, 0.8, n_fraud)    # median ~RM400

    # Hour of day: legit peaks in the afternoon, fraud often 12am-5am
    hour = np.empty(N_TX, dtype=int)
    hour[~is_fraud] = np.round(rng.normal(14, 5, n_legit)).astype(int) % 24
    night = rng.random(n_fraud) < 0.6
    fraud_hours = rng.integers(0, 24, n_fraud)
    fraud_hours[night] = rng.integers(0, 6, night.sum())
    hour[is_fraud] = fraud_hours

    # Behaviour flags (probabilities differ between legit and fraud)
    new_device = np.where(is_fraud, rng.random(N_TX) < 0.80, rng.random(N_TX) < 0.03)
    new_payee = np.where(is_fraud, rng.random(N_TX) < 0.90, rng.random(N_TX) < 0.15)

    # Transactions in the last hour (fraudsters move money fast)
    tx_last_hour = np.where(is_fraud, rng.poisson(3, N_TX), rng.poisson(0.5, N_TX))

    df = pd.DataFrame({
        "sender": sender,
        "receiver": receiver,
        "amount": amount.round(2),
        "hour": hour,
        "account_age_days": account_age[sender],
        "new_device": new_device.astype(int),
        "new_payee": new_payee.astype(int),
        "tx_last_hour": tx_last_hour,
        "is_fraud": is_fraud.astype(int),
    })
    return df, mules


if __name__ == "__main__":
    df, mules = generate()
    df.to_csv("transactions.csv", index=False)
    pd.Series(mules, name="mule_account").to_csv("mules.csv", index=False)
    print(f"{len(df):,} transactions, {df.is_fraud.sum():,} fraud ({df.is_fraud.mean():.2%})")
    print(df.groupby("is_fraud")[["amount", "new_device", "new_payee", "tx_last_hour"]].mean().round(2))
