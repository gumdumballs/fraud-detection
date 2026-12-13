"""Stage 3 (simplified): real-time fraud scoring API.

Run:  uvicorn app:app --reload
Docs: http://127.0.0.1:8000/docs  (interactive page to try it)
"""
import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

bundle = joblib.load("model.joblib")
model, threshold, FEATURES = bundle["model"], bundle["threshold"], bundle["features"]
explainer = shap.TreeExplainer(model)

app = FastAPI(title="Fraud Scoring API")


class Transaction(BaseModel):
    amount: float = Field(ge=0, description="Amount in RM")
    hour: int = Field(ge=0, le=23)
    account_age_days: int = Field(ge=0)
    new_device: int = Field(ge=0, le=1)
    new_payee: int = Field(ge=0, le=1)
    tx_last_hour: int = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(tx: Transaction):
    row = pd.DataFrame([tx.model_dump()])[FEATURES]
    risk = float(model.predict_proba(row)[0, 1])

    # SHAP: how much each feature pushed this score up (+) or down (-).
    contrib = explainer.shap_values(row)[0]
    top = sorted(zip(FEATURES, contrib), key=lambda p: abs(p[1]), reverse=True)[:3]

    return {
        "risk_score": round(risk, 4),
        "decision": "BLOCK_AND_REVIEW" if risk >= threshold else "ALLOW",
        "top_reasons": [{"feature": f, "impact": round(float(v), 3)} for f, v in top],
    }
