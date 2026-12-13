"""Tiny test: python -m pytest test_api.py  (needs: pip install pytest httpx)"""
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

SUSPICIOUS = {"amount": 900, "hour": 3, "account_age_days": 20,
              "new_device": 1, "new_payee": 1, "tx_last_hour": 4}
NORMAL = {"amount": 25, "hour": 14, "account_age_days": 900,
          "new_device": 0, "new_payee": 0, "tx_last_hour": 0}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_suspicious_is_blocked():
    r = client.post("/score", json=SUSPICIOUS).json()
    assert r["decision"] == "BLOCK_AND_REVIEW"


def test_normal_is_allowed():
    r = client.post("/score", json=NORMAL).json()
    assert r["decision"] == "ALLOW"


def test_bad_input_rejected():
    assert client.post("/score", json={**NORMAL, "hour": 99}).status_code == 422
