import argparse
import logging
import os
import tracemalloc
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from attrition_risk import Predictor
from attrition_risk.predict import ModelArtifactError
from attrition_risk.preprocess import InputValidationError

logger = logging.getLogger("uvicorn.error")
SERVICE_VERSION = "0.3.0"


class EmployeeRequest(BaseModel):
    """One employee record. Unknown fields, including the sensitive attributes, are rejected."""

    model_config = ConfigDict(extra="forbid")

    BusinessTravel: Literal["Non-Travel", "Travel_Frequently", "Travel_Rarely"]
    DailyRate: int = Field(ge=1)
    Department: Literal["Human Resources", "Research & Development", "Sales"]
    DistanceFromHome: int = Field(ge=0, le=200)
    Education: int = Field(ge=1, le=5)
    EducationField: Literal[
        "Human Resources", "Life Sciences", "Marketing", "Medical", "Other", "Technical Degree"
    ]
    EnvironmentSatisfaction: int = Field(ge=1, le=4)
    HourlyRate: int = Field(ge=1)
    JobInvolvement: int = Field(ge=1, le=4)
    JobLevel: int = Field(ge=1, le=5)
    JobRole: Literal[
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative",
    ]
    JobSatisfaction: int = Field(ge=1, le=4)
    MonthlyIncome: int = Field(ge=1)
    MonthlyRate: int = Field(ge=1)
    NumCompaniesWorked: int = Field(ge=0, le=50)
    OverTime: Literal["No", "Yes"]
    PercentSalaryHike: int = Field(ge=0, le=100)
    PerformanceRating: int = Field(ge=1, le=4)
    RelationshipSatisfaction: int = Field(ge=1, le=4)
    StockOptionLevel: int = Field(ge=0, le=3)
    TotalWorkingYears: int = Field(ge=0, le=60)
    TrainingTimesLastYear: int = Field(ge=0, le=50)
    WorkLifeBalance: int = Field(ge=1, le=4)
    YearsAtCompany: int = Field(ge=0, le=60)
    YearsInCurrentRole: int = Field(ge=0, le=60)
    YearsSinceLastPromotion: int = Field(ge=0, le=60)
    YearsWithCurrManager: int = Field(ge=0, le=60)


class PredictionResponse(BaseModel):
    flagged: int
    risk_band: Literal["Not flagged", "Raised", "High"]
    risk_score: float = Field(description="Model score, NOT a calibrated probability of leaving")
    threshold: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    employees: list[EmployeeRequest]
    chunk_size: int | None = Field(default=None, ge=1)


# Load the model at import so the service fails fast if it cannot predict.
THRESHOLD = float(os.getenv("ATTRITION_THRESHOLD", "0.5"))
predictor = Predictor(
    model_uri=os.getenv("ATTRITION_MODEL_URI") or None,
    fallback_path=Path(os.getenv("ATTRITION_MODEL_PATH", "models/best_model.pkl")).resolve(),
    threshold=THRESHOLD,
    tracking_uri=os.getenv("ATTRITION_TRACKING_URI") or None,
)

app = FastAPI(
    title="Employee Attrition Risk API",
    version=SERVICE_VERSION,
    description="Decision support for HR: flags employees who may be at risk of leaving, "
    "to prompt a supportive conversation reviewed by a named HR reviewer.",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Did the service start with its predictor loaded? Says nothing about accuracy or fairness."""
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    """Non-sensitive information about the model and how it may be used (from docs/model_card.md)."""
    return {
        "model_name": "EmployeeAttritionModel (logistic regression, no sensitive inputs)",
        "model_version": os.getenv("ATTRITION_MODEL_VERSION", "unassigned"),
        "service_version": SERVICE_VERSION,
        "threshold": predictor.threshold,
        "intended_use": "Decision support only: a flag prompts a supportive conversation led by a named "
        "HR reviewer, who decides and can disregard it.",
        "out_of_scope": [
            "pay, promotion, performance, training, redundancy, dismissal or recruitment decisions",
            "any automated action on an employee",
        ],
        "known_limitations": [
            "misses most leavers aged 50 and over: no flag is not evidence of staying",
            "risk_score is not a calibrated probability",
            "trained on fictional IBM data; re-validate and re-audit on real data before use",
        ],
        "inputs_excluded": ["Age", "Gender", "MaritalStatus"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(employee: EmployeeRequest) -> PredictionResponse:
    try:
        return PredictionResponse(**predictor.predict_one(employee.model_dump()))
    except InputValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500, detail="Prediction failed; check the service logs."
        ) from error


@app.post("/predict-batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchRequest, response: Response) -> list[PredictionResponse]:
    """Score many employees in one request, in input order."""
    try:
        records = [item.model_dump() for item in request.employees]
        tracemalloc.start()
        try:
            results = predictor.predict_batch(records, chunk_size=request.chunk_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        response.headers["X-Attrition-Peak-Python-Bytes"] = str(peak_bytes)
        return [PredictionResponse(**r) for r in results]
    except InputValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ModelArtifactError as error:
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=500, detail="Prediction failed; check the service logs."
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Employee Attrition Risk API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("attrition_risk.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
