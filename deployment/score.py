
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from azureml_inference_server_http.api.aml_response import AMLResponse

logger = logging.getLogger(__name__)

model = None

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

EXPECTED_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

MAX_BATCH_SIZE = 100


def init():
    global model

    model_dir = Path(os.environ["AZUREML_MODEL_DIR"])

    candidates = list(
        model_dir.rglob("approved_model/model.joblib")
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one approved model artifact."
        )

    model_path = candidates[0]

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "Model does not support probability prediction."
        )

    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError(
            "Model feature schema is unavailable."
        )

    if set(model.feature_names_in_) != set(EXPECTED_FEATURES):
        raise RuntimeError(
            "Model feature schema does not match inference schema."
        )

    logger.info("Approved telecom churn model loaded.")


def validate_input(payload):

    if not isinstance(payload, dict):
        raise ValueError("Request must be a JSON object.")

    records = payload.get("data")

    if not isinstance(records, list) or not records:
        raise ValueError(
            "'data' must contain a non-empty list of customers."
        )

    if len(records) > MAX_BATCH_SIZE:
        raise ValueError(
            f"Maximum batch size is {MAX_BATCH_SIZE}."
        )

    for record in records:

        if not isinstance(record, dict):
            raise ValueError(
                "Each customer must be a JSON object."
            )

        missing = set(EXPECTED_FEATURES) - set(record)

        if missing:
            raise ValueError(
                f"Missing required features: {sorted(missing)}"
            )

        unexpected = set(record) - set(EXPECTED_FEATURES)

        if unexpected:
            raise ValueError(
                "Unexpected input features detected."
            )

    frame = pd.DataFrame(records)

    for column in NUMERIC_FEATURES:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

        if not np.isfinite(frame[column]).all():
            raise ValueError(
                f"Invalid numeric value in {column}."
            )

        if (frame[column] < 0).any():
            raise ValueError(
                f"{column} cannot be negative."
            )

    if not frame["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError(
            "SeniorCitizen must be 0 or 1."
        )

    if (frame["tenure"] % 1 != 0).any():
        raise ValueError(
            "Tenure must be a whole number."
        )

    for column in CATEGORICAL_FEATURES:

        valid = frame[column].map(
            lambda value:
            isinstance(value, str) and bool(value.strip())
        )

        if not valid.all():
            raise ValueError(
                f"Invalid categorical value in {column}."
            )

        frame[column] = frame[column].str.strip()

    return frame[list(model.feature_names_in_)]


def classify_risk(probability):

    if probability >= 0.70:
        return "High"

    if probability >= 0.40:
        return "Medium"

    return "Low"


def run(raw_data):

    try:

        if isinstance(raw_data, (str, bytes)):
            payload = json.loads(raw_data)
        else:
            payload = raw_data

        frame = validate_input(payload)

    except (ValueError, TypeError) as exc:

        return AMLResponse(
            json.dumps({
                "status": "error",
                "error_type": "ValidationError",
                "message": str(exc)
            }),
            400,
            json_str=True
        )

    try:

        predictions = model.predict(frame)

        classes = list(model.classes_)
        churn_index = classes.index(1)

        probabilities = model.predict_proba(
            frame
        )[:, churn_index]

        results = []

        for prediction, probability in zip(
            predictions,
            probabilities
        ):

            probability = float(probability)

            results.append({
                "churn_prediction": int(prediction),
                "prediction_label": (
                    "Churn" if int(prediction) == 1
                    else "No Churn"
                ),
                "churn_probability": round(probability, 6),
                "retention_probability": round(
                    1 - probability, 6
                ),
                "risk_level": classify_risk(probability)
            })

        return {
            "status": "success",
            "model_name": "telecom-churn-model",
            "model_version": os.getenv(
                "DEPLOYED_MODEL_VERSION", "unknown"
            ),
            "prediction_count": len(results),
            "predictions": results
        }

    except Exception:

        logger.exception("Inference execution failed.")

        return AMLResponse(
            json.dumps({
                "status": "error",
                "error_type": "InferenceError",
                "message": "Prediction could not be completed."
            }),
            500,
            json_str=True
        )
