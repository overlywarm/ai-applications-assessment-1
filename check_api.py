import json
import sys
from pathlib import Path

import httpx

root = Path(__file__).resolve().parent
base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
employee = json.loads((root / "tests/examples/request.json").read_text())

with httpx.Client(base_url=base_url, timeout=30.0) as client:
    health = client.get("/health")
    print("health:", health.status_code, health.json())
    assert health.status_code == 200

    info = client.get("/model-info")
    print("model info:", info.status_code, json.dumps(info.json(), indent=2))
    assert info.status_code == 200

    response = client.post("/predict", json=employee)
    print("prediction:", response.status_code, response.json())
    assert response.status_code == 200
    assert set(response.json()) == {"flagged", "risk_band", "risk_score", "threshold"}
    (root / "tests/examples/response.json").write_text(json.dumps(response.json(), indent=2) + "\n")

    missing = dict(employee)
    missing.pop("OverTime")
    invalid = client.post("/predict", json=missing)
    print("invalid request (missing OverTime):", invalid.status_code)
    assert invalid.status_code == 422

    sensitive = dict(employee, Age=45)
    rejected = client.post("/predict", json=sensitive)
    print("request containing Age:", rejected.status_code)
    assert rejected.status_code == 422

    batch = client.post("/predict-batch", json={"employees": [employee, employee], "chunk_size": 1})
    print(
        "batch:",
        batch.status_code,
        len(batch.json()),
        "results; peak bytes",
        batch.headers.get("X-Attrition-Peak-Python-Bytes"),
    )
    assert batch.status_code == 200

print("API checks passed.")
