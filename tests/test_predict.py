import json
from pathlib import Path

import numpy as np
import pytest

from attrition_risk import Predictor
from attrition_risk.config import FEATURE_COLUMNS
from attrition_risk.predict import ModelArtifactError
from attrition_risk.preprocess import InputValidationError, employee_to_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MLFLOW_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'logs' / 'mlflow.db'}"
MODEL_URI = "models:/EmployeeAttritionModel@challenger"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"


def valid_employee():
    """A synthetic employee record that meets the contract."""
    return json.loads((PROJECT_ROOT / "tests" / "examples" / "request.json").read_text())


def test_frame_has_trained_feature_order():
    frame = employee_to_frame(valid_employee())
    assert frame.shape == (1, len(FEATURE_COLUMNS))
    assert frame.columns.tolist() == FEATURE_COLUMNS


def test_missing_feature_is_rejected():
    employee = valid_employee()
    employee.pop("MonthlyIncome")
    with pytest.raises(InputValidationError, match="Missing required"):
        employee_to_frame(employee)


@pytest.mark.parametrize("field", ["Age", "Gender", "MaritalStatus"])
def test_sensitive_attributes_are_rejected(field):
    employee = valid_employee()
    employee[field] = 40 if field == "Age" else "x"
    with pytest.raises(InputValidationError, match="Sensitive attribute"):
        employee_to_frame(employee)


def test_bad_number_is_rejected():
    employee = valid_employee()
    employee["MonthlyIncome"] = "unknown"
    with pytest.raises(InputValidationError, match="finite number"):
        employee_to_frame(employee)


def test_unknown_category_is_rejected():
    employee = valid_employee()
    employee["OverTime"] = "Sometimes"
    with pytest.raises(InputValidationError, match="OverTime must be one of"):
        employee_to_frame(employee)


def test_out_of_range_survey_score_is_rejected():
    employee = valid_employee()
    employee["JobSatisfaction"] = 7
    with pytest.raises(InputValidationError, match="between 1 and 4"):
        employee_to_frame(employee)


def test_inconsistent_tenure_is_rejected():
    employee = valid_employee()
    employee["YearsAtCompany"] = 20  # more than TotalWorkingYears (10)
    with pytest.raises(InputValidationError, match="cannot exceed TotalWorkingYears"):
        employee_to_frame(employee)


def test_prediction_response_schema():
    result = Predictor(
        model_uri=MODEL_URI, fallback_path=MODEL_PATH, tracking_uri=MLFLOW_TRACKING_URI
    ).predict_one(valid_employee())
    assert set(result) == {"flagged", "risk_band", "risk_score", "threshold"}
    assert result["flagged"] in (0, 1)
    assert 0 <= result["risk_score"] <= 1
    assert result["flagged"] == int(result["risk_score"] >= result["threshold"])
    assert result["risk_band"] in {"Not flagged", "Raised", "High"}


def test_local_fallback_can_predict():
    result = Predictor(model_uri=None, fallback_path=MODEL_PATH).predict_one(valid_employee())
    assert set(result) == {"flagged", "risk_band", "risk_score", "threshold"}


def test_missing_model_file_is_reported(tmp_path):
    with pytest.raises(ModelArtifactError, match="Local fallback model not found"):
        Predictor(model_uri=None, fallback_path=tmp_path / "absent.pkl")


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        Predictor(model_uri=None, threshold=float("nan"))


def test_model_location_must_be_supplied():
    with pytest.raises(ModelArtifactError, match="Supply an MLflow model URI"):
        Predictor(model_uri=None)


def test_bands_follow_threshold():
    """Band rules: below threshold -> Not flagged; flagged and >= 0.70 -> High; otherwise Raised."""
    p = object.__new__(Predictor)
    p.threshold = 0.5
    assert p._result(0.49)["risk_band"] == "Not flagged"
    assert p._result(0.60)["risk_band"] == "Raised"
    assert p._result(0.80)["risk_band"] == "High"


def test_batch_matches_single_and_chunked():
    """Batch results equal single results, in order, with one model call per chunk."""

    class OrderedModel:
        def __init__(self):
            self.calls = []

        def predict_proba(self, features):
            self.calls.append(len(features))
            positive = features["DistanceFromHome"].to_numpy() / 100
            return np.column_stack((1 - positive, positive))

    predictor = object.__new__(Predictor)
    predictor.model = OrderedModel()
    predictor.positive_class_index = 1
    predictor.threshold = 0.5
    employees = []
    for distance in (21, 77, 43):
        e = valid_employee()
        e["DistanceFromHome"] = distance
        employees.append(e)
    expected = [predictor.predict_one(e) for e in employees]
    predictor.model.calls.clear()
    assert predictor.predict_batch([]) == []
    assert predictor.model.calls == []
    assert predictor.predict_batch(employees) == expected
    assert [r["risk_score"] for r in expected] == [0.21, 0.77, 0.43]
    assert predictor.model.calls == [3]
    predictor.model.calls.clear()
    assert predictor.predict_batch(employees, chunk_size=2) == expected
    assert predictor.model.calls == [2, 1]
    with pytest.raises(ValueError, match="chunk_size"):
        predictor.predict_batch(employees, chunk_size=0)
