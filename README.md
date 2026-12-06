# Employee Attrition Prediction

Predicts whether an employee will leave the organisation, using the IBM HR Analytics Employee Attrition & Performance dataset.

## Project Structure

```text
ai-applications-assessment-1/
├── config/          # config.yaml: data path, target, dropped columns, random seed
├── data/
│   └── raw/         # original dataset (downloaded separately, never edited)
├── logs/            # experiments.csv: one row per training run
├── docs/            # project documentation (problem framing, fairness audit, model card, ADR)
├── models/          # saved trained models
├── reports/
│   └── figures/     # saved figures
├── scripts/         # runnable steps (01_eda.py, ...)
├── src/attrition/   # reusable project code
├── tests/           # pytest tests
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

IBM HR Analytics Employee Attrition & Performance, from Kaggle:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset/data

The dataset is not stored in this repository. Download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from the link above and place it here:

```text
data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

The file has 1,470 rows and 35 columns. Do not edit it; all cleaning happens in `src/attrition/data.py`.

## Setup (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python scripts/01_eda.py       # exploratory analysis -> reports/figures/, reports/eda_*.csv
python scripts/02_train.py     # train, cross-validate and test all candidates -> logs/experiments.csv, models/
python scripts/03_evaluate.py  # ROC/PR curves, confusion matrices, threshold table, leakage checks
python scripts/04_fairness_audit.py  # group metrics, proxy check, with/without sensitive inputs -> docs/fairness_audit.md evidence
python scripts/05_explain_monitor.py # permutation importance, SHAP, MLflow registry, drift check, retraining signal
python scripts/06_scaling_analysis.py # needs the API running: latency, batch and chunking measurements
mlflow ui --backend-store-uri sqlite:///logs/mlflow.db   # view the registered model (http://127.0.0.1:5000)
pytest                         # run the tests
```

Model settings live in `config/train_config.yaml`. Trained models (`models/*.pkl`) are not committed; re-run `scripts/02_train.py` to rebuild them.

All randomness uses the seed in `config/config.yaml` so results can be reproduced.

## Using the attrition_risk package

`attrition_risk/` is a small installable package for **prediction only**; training stays in `src/` and `scripts/`.

- `requirements.txt` = the full development environment (training, tests).
- `pyproject.toml` = the direct runtime requirements of the package, pinned to the versions that trained the model.

```bash
python -m pytest                                    # all tests
python -m pip wheel . --no-deps --wheel-dir dist    # build dist/attrition_risk-0.3.0-py3-none-any.whl
```

Use it from another program (the model file is supplied separately; it is not inside the wheel):

```python
from attrition_risk import Predictor
predictor = Predictor(model_uri=None, fallback_path="models/best_model.pkl")
predictor.predict_one(employee)      # employee = dict with the 27 inputs, see tests/examples/request.json
# -> {"flagged": 0, "risk_band": "Not flagged", "risk_score": 0.10, "threshold": 0.5}
```

`risk_score` is not a calibrated probability. Age, Gender and MaritalStatus are rejected as inputs (fairness audit, option b).

### API

```bash
attrition-api --host 127.0.0.1 --port 8000     # or: python -m uvicorn attrition_risk.api:app
python check_api.py                            # health, model-info, predict, invalid requests, batch
```

Open http://127.0.0.1:8000/docs for the endpoints: `/health`, `/model-info`, `/predict`, `/predict-batch`.
Settings: `ATTRITION_THRESHOLD` (default 0.5), `ATTRITION_MODEL_PATH`, `ATTRITION_MODEL_URI`, `ATTRITION_TRACKING_URI`, `ATTRITION_MODEL_VERSION`.

### Docker

```bash
python -m pip wheel . --no-deps --wheel-dir dist
docker build --tag attrition-api:0.3.0 .
docker run --rm --name attrition-api -p 127.0.0.1:8001:8000 attrition-api:0.3.0
python check_api.py http://127.0.0.1:8001
```

Deployment decision and evidence: `docs/adr_deployment_pattern.md`.
