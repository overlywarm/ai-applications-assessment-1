import logging
import math
import pickle
from pathlib import Path
from typing import Any, Iterable, Mapping

from attrition_risk.config import HIGH_BAND
from attrition_risk.preprocess import employee_to_frame, employees_to_frame

logger = logging.getLogger(__name__)


class ModelArtifactError(RuntimeError):
    """A model artefact cannot satisfy the prediction contract."""


def load_prediction_model(
    model_uri: str | None, fallback_path: Path | str | None = None, tracking_uri: str | None = None
):
    """Load from an MLflow model URI first; if that fails, use the trusted local pickle."""
    if not model_uri and fallback_path is None:
        raise ModelArtifactError("Supply an MLflow model URI or a trusted local fallback path")

    mlflow_error = None
    if model_uri:
        try:
            import mlflow
            import mlflow.sklearn

            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
                mlflow.set_registry_uri(tracking_uri)
            model = mlflow.sklearn.load_model(model_uri)
            logger.info("Loaded prediction model from MLflow URI %s", model_uri)
            return model
        except Exception as exc:  # fall back to the local artefact below
            mlflow_error = exc
            logger.warning(
                "MLflow model load failed for %s; %s",
                model_uri,
                (
                    "trying the supplied local fallback"
                    if fallback_path
                    else "no local fallback supplied"
                ),
            )

    if fallback_path is None:
        raise ModelArtifactError(
            "MLflow model load failed and no local fallback path was supplied"
        ) from mlflow_error
    fallback_path = Path(fallback_path)
    if not fallback_path.is_file():
        message = f"Local fallback model not found: {fallback_path}"
        if mlflow_error is not None:
            message = f"MLflow load failed and {message.lower()}"
        raise ModelArtifactError(message) from mlflow_error
    try:
        with fallback_path.open(
            "rb"
        ) as model_file:  # only ever load artefacts you created yourself
            model = pickle.load(model_file)
    except Exception as exc:
        raise ModelArtifactError(f"Could not load trusted local model: {fallback_path}") from exc
    logger.info("Loaded prediction model from local fallback %s", fallback_path)
    return model


class Predictor:
    """Score employees with the fitted attrition pipeline. The model is loaded once, on creation."""

    def __init__(
        self,
        *,
        model_uri: str | None,
        fallback_path: Path | str | None = None,
        threshold: float = 0.5,
        tracking_uri: str | None = None,
    ):
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold must be a finite number in [0, 1]") from exc
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be a finite number in [0, 1]")
        self.threshold = threshold

        model = load_prediction_model(
            model_uri=model_uri, fallback_path=fallback_path, tracking_uri=tracking_uri
        )
        if not callable(getattr(model, "predict_proba", None)):
            raise ModelArtifactError("Model must provide predict_proba")
        classes = getattr(model, "classes_", None)
        if classes is None or len(classes) != 2 or set(classes) != {0, 1}:
            raise ModelArtifactError("Model must be fitted with classes 0 and 1")
        self.positive_class_index = list(classes).index(1)
        self.model = model

    def _result(self, score: float) -> dict[str, Any]:
        """Turn one score into the response shown to callers."""
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ModelArtifactError("Model returned an invalid score")
        flagged = score >= self.threshold
        band = (
            "High"
            if flagged and score >= max(HIGH_BAND, self.threshold)
            else "Raised" if flagged else "Not flagged"
        )
        return {
            "flagged": int(flagged),
            "risk_band": band,
            "risk_score": score,
            "threshold": self.threshold,
        }

    def predict_one(self, employee: Mapping[str, Any]) -> dict[str, Any]:
        """Score one employee. Returns flagged (0/1), risk_band, risk_score and threshold."""
        features = employee_to_frame(employee)
        try:
            score = float(self.model.predict_proba(features)[0, self.positive_class_index])
        except Exception as exc:
            raise ModelArtifactError(
                "Prediction failed; check the fitted pipeline and feature schema"
            ) from exc
        logger.info("Prediction completed")
        return self._result(score)

    def predict_batch(
        self, employees: Iterable[Mapping[str, Any]], chunk_size: int | None = None
    ) -> list[dict[str, Any]]:
        """Score employees in input order, one model call per chunk."""
        if chunk_size is not None and (
            isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1
        ):
            raise ValueError("chunk_size must be a positive integer or None")
        records = list(employees)
        if not records:
            return []
        group_size = chunk_size or len(records)
        results: list[dict[str, Any]] = []
        for start in range(0, len(records), group_size):
            group = records[start : start + group_size]
            features = employees_to_frame(group)  # one DataFrame per chunk (see preprocess.py)
            try:
                positive = self.model.predict_proba(features)[:, self.positive_class_index]
            except Exception as exc:
                raise ModelArtifactError(
                    "Batch prediction failed; check the fitted pipeline and feature schema"
                ) from exc
            if len(positive) != len(group):
                raise ModelArtifactError("Model returned the wrong number of scores")
            results.extend(self._result(float(v)) for v in positive)
        logger.info("Batch prediction completed for %d employees", len(records))
        return results
