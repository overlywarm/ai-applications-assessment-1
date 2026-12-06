import math
from numbers import Real
from typing import Any, Mapping

import pandas as pd

from attrition_risk.config import CATEGORIES, EXCLUDED_SENSITIVE, FEATURE_COLUMNS, NUMERIC_RANGES


class InputValidationError(ValueError):
    """The supplied employee record does not meet the prediction contract."""


def validate_employee(employee: Mapping[str, Any]) -> dict[str, Any]:
    """Check one record against the contract and return its cleaned values."""
    if not isinstance(employee, Mapping):
        raise InputValidationError("Prediction input must be a mapping")

    sensitive = [name for name in EXCLUDED_SENSITIVE if name in employee]
    if sensitive:
        raise InputValidationError(
            f"Sensitive attribute(s) must not be sent: {sensitive} (removed after the fairness audit)"
        )
    missing = [name for name in FEATURE_COLUMNS if name not in employee]
    if missing:
        raise InputValidationError(f"Missing required feature(s): {missing}")
    unexpected = [name for name in employee if name not in FEATURE_COLUMNS]
    if unexpected:
        raise InputValidationError(f"Unexpected feature(s): {unexpected}")

    values: dict[str, Any] = {}
    for name in FEATURE_COLUMNS:
        value = employee[name]
        if name in CATEGORIES:
            if value not in CATEGORIES[name]:
                raise InputValidationError(f"{name} must be one of {CATEGORIES[name]}")
            values[name] = value
            continue
        # Numeric column: no missing values in this dataset, so a value is required.
        if value is None or isinstance(value, bool) or not isinstance(value, (str, Real)):
            raise InputValidationError(f"Feature must be numeric: {name}")
        try:
            number = float(value)
        except ValueError:
            raise InputValidationError(f"Feature must be a finite number: {name}") from None
        if not math.isfinite(number):
            raise InputValidationError(f"Feature must be a finite number: {name}")
        low, high = NUMERIC_RANGES[name]
        if not low <= number <= high:
            raise InputValidationError(f"{name} must be between {low} and {high}")
        values[name] = int(number) if number.is_integer() else number

    # Consistency checks between related tenure fields (data validation).
    if values["YearsInCurrentRole"] > values["YearsAtCompany"]:
        raise InputValidationError("YearsInCurrentRole cannot exceed YearsAtCompany")
    if values["YearsWithCurrManager"] > values["YearsAtCompany"]:
        raise InputValidationError("YearsWithCurrManager cannot exceed YearsAtCompany")
    if values["YearsAtCompany"] > values["TotalWorkingYears"]:
        raise InputValidationError("YearsAtCompany cannot exceed TotalWorkingYears")
    return values


def employees_to_frame(employees) -> pd.DataFrame:
    """Validate many records and build one DataFrame in the fitted column order."""
    return pd.DataFrame([validate_employee(e) for e in employees], columns=FEATURE_COLUMNS)


def employee_to_frame(employee: Mapping[str, Any]) -> pd.DataFrame:
    """Validate one record and return it as a one-row DataFrame in the fitted column order."""
    return employees_to_frame([employee])
