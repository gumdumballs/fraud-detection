# Payment Fraud Detection & Analytics

End-to-end fraud detection on **synthetic** payment transactions, inspired by Malaysian
scam patterns (new-device logins, new payees, rapid transfers to mule accounts).

**Stack:** Python, XGBoost, SHAP, FastAPI, Power BI

## What it does
1. `generate_data.py` creates 100,000 synthetic transactions (~1% fraud).
2. `train.py` trains an XGBoost model with a time-based split and a threshold tuned for 90% precision.
3. `app.py` serves a FastAPI endpoint returning a risk score, a decision and the top 3 SHAP reasons.
4. `export_for_powerbi.py` scores every transaction and exports a CSV for a Power BI dashboard.

## Results (test set, synthetic data)
| Metric | Value |
|---|---|
| PR-AUC | 0.955 (random baseline 0.011) |
| Precision | 0.90 |
| Recall | 0.88 |

> The data is synthetic and the fraud patterns were designed to be learnable, so real-world
> performance would be lower.

## Run it
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt pytest httpx
python generate_data.py
python train.py
python -m pytest test_api.py
uvicorn app:app --reload
```
Then open http://127.0.0.1:8000/docs and try `POST /score`.

Example body:
```json
{"amount": 900, "hour": 3, "account_age_days": 20, "new_device": 1, "new_payee": 1, "tx_last_hour": 4}
```

## Power BI
```bash
python export_for_powerbi.py
```
Load `powerbi_transactions.csv` in Power BI Desktop. Filter model-performance visuals to `dataset = Test`.

## Next steps
- Mule-account ring detection with graph analysis (NetworkX)
