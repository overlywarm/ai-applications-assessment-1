import json
from pathlib import Path

from fastapi.testclient import TestClient

from attrition_risk.api import app
from attrition_risk.api import predictor as api_predictor

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def employee():
    return json.loads((ROOT / "tests/examples/request.json").read_text())


def test_health_and_model_info():
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["inputs_excluded"] == ["Age", "Gender", "MaritalStatus"]
    assert 0 <= info["threshold"] <= 1


def test_prediction_contract():
    response = client.post("/predict", json=employee())
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"flagged", "risk_band", "risk_score", "threshold"}
    assert result["flagged"] in (0, 1)
    assert 0 <= result["risk_score"] <= 1


def test_missing_field_is_rejected():
    e = employee()
    e.pop("OverTime")
    assert client.post("/predict", json=e).status_code == 422


def test_sensitive_attribute_is_rejected():
    """Protects the fairness-audit decision: Age, Gender and MaritalStatus cannot be sent."""
    e = employee()
    e["Age"] = 45
    assert client.post("/predict", json=e).status_code == 422


def test_inconsistent_record_is_rejected():
    e = employee()
    e["YearsInCurrentRole"] = 9  # more than YearsAtCompany (5)
    assert client.post("/predict", json=e).status_code == 422


def test_batch_endpoint_contract(monkeypatch):
    """The HTTP layer keeps input order and passes chunk_size through."""
    first, second = employee(), employee()
    first["DistanceFromHome"], second["DistanceFromHome"] = 21, 77

    def ordered_batch(records, chunk_size=None):
        assert chunk_size == 1
        return [
            {
                "flagged": int(r["DistanceFromHome"] >= 50),
                "risk_band": "Not flagged",
                "risk_score": r["DistanceFromHome"] / 100,
                "threshold": 0.5,
            }
            for r in records
        ]

    monkeypatch.setattr(api_predictor, "predict_batch", ordered_batch)
    response = client.post("/predict-batch", json={"employees": [first, second], "chunk_size": 1})
    assert response.status_code == 200
    assert [r["risk_score"] for r in response.json()] == [0.21, 0.77]
    assert int(response.headers["X-Attrition-Peak-Python-Bytes"]) >= 0
    invalid = employee()
    invalid.pop("OverTime")
    assert client.post("/predict-batch", json={"employees": [invalid]}).status_code == 422
