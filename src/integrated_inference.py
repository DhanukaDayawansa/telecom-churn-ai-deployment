
import argparse
import json
import math
import os
import time

from pathlib import Path
from urllib.parse import urlparse

import requests

from foundation_model.retention_service import RetentionService


ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_REQUEST_PATH = (
    ROOT_DIR / "deployment" / "sample_request.json"
)


class AzureInferenceError(RuntimeError):
    pass


class AzureChurnClient:

    def __init__(self):

        self.endpoint_url = os.getenv(
            "AZURE_ML_ENDPOINT_URL", ""
        ).strip()

        self.endpoint_key = os.getenv(
            "AZURE_ML_ENDPOINT_KEY", ""
        ).strip()

        if not self.endpoint_url:
            raise AzureInferenceError(
                "Azure ML endpoint URL is missing."
            )

        if not self.endpoint_key:
            raise AzureInferenceError(
                "Azure ML endpoint key is missing."
            )

        parsed_url = urlparse(self.endpoint_url)

        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or not parsed_url.hostname.endswith(
                ".inference.ml.azure.com"
            )
        ):
            raise AzureInferenceError(
                "Invalid Azure ML endpoint URL."
            )

    def predict(self, customer: dict) -> dict:

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.endpoint_key}",
        }

        payload = {
            "data": [customer]
        }

        start = time.perf_counter()

        try:

            response = requests.post(
                self.endpoint_url,
                headers=headers,
                json=payload,
                timeout=(10, 30),
                allow_redirects=False,
            )

        except requests.RequestException:

            raise AzureInferenceError(
                "Azure ML endpoint connection failed."
            ) from None

        if response.status_code != 200:

            raise AzureInferenceError(
                "Azure ML inference failed. "
                f"HTTP status: {response.status_code}."
            )

        try:

            result = response.json()

            # Handle double-encoded JSON responses.
            if isinstance(result, str):
                result = json.loads(result)

        except (ValueError, TypeError):

            raise AzureInferenceError(
                "Azure ML returned invalid JSON."
            ) from None

        if not isinstance(result, dict):
            raise AzureInferenceError(
                "Invalid Azure ML response structure."
            )

        if result.get("status") != "success":
            raise AzureInferenceError(
                "Azure ML prediction was unsuccessful."
            )

        if result.get("model_name") != "telecom-churn-model":
            raise AzureInferenceError(
                "Unexpected deployed model."
            )

        if str(result.get("model_version")) != "2":
            raise AzureInferenceError(
                "Unexpected deployed model version."
            )

        predictions = result.get("predictions")

        if (
            not isinstance(predictions, list)
            or len(predictions) != 1
            or result.get("prediction_count") != 1
        ):
            raise AzureInferenceError(
                "Unexpected prediction count."
            )

        prediction = predictions[0]

        if not isinstance(prediction, dict):
            raise AzureInferenceError(
                "Invalid prediction structure."
            )

        probability = prediction.get(
            "churn_probability"
        )

        retention_probability = prediction.get(
            "retention_probability"
        )

        for value in (
            probability,
            retention_probability,
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise AzureInferenceError(
                    "Invalid prediction probability."
                )

        if not math.isclose(
            probability + retention_probability,
            1.0,
            abs_tol=0.000002,
        ):
            raise AzureInferenceError(
                "Inconsistent prediction probabilities."
            )

        if probability >= 0.70:
            expected_risk = "High"

        elif probability >= 0.40:
            expected_risk = "Medium"

        else:
            expected_risk = "Low"

        if prediction.get("risk_level") != expected_risk:
            raise AzureInferenceError(
                "Inconsistent Azure ML risk classification."
            )

        churn_prediction = prediction.get(
            "churn_prediction"
        )

        if (
            type(churn_prediction) is not int
            or churn_prediction not in (0, 1)
        ):
            raise AzureInferenceError(
                "Invalid churn prediction label."
            )

        expected_label = (
            "Churn" if churn_prediction == 1
            else "No Churn"
        )

        if prediction.get("prediction_label") != expected_label:
            raise AzureInferenceError(
                "Inconsistent prediction label."
            )

        elapsed = time.perf_counter() - start

        return {
            "provider": "Microsoft Azure ML",
            "model_name": result["model_name"],
            "model_version": str(
                result["model_version"]
            ),
            "response_time_seconds": round(
                elapsed, 3
            ),
            "prediction": {
                "churn_prediction": churn_prediction,
                "prediction_label": expected_label,
                "churn_probability": probability,
                "retention_probability": retention_probability,
                "risk_level": expected_risk,
            },
        }


class IntegratedInferenceService:

    def __init__(self):

        self.azure_client = AzureChurnClient()

        self.retention_service = RetentionService()

    def predict_and_recommend(
        self,
        customer: dict,
        force_fallback: bool = False,
    ) -> dict:

        if not isinstance(customer, dict):
            raise ValueError(
                "Customer input must be a dictionary."
            )

        start = time.perf_counter()

        # Stage 1: Retrieve a live Azure ML prediction.
        azure_result = self.azure_client.predict(
            customer
        )

        prediction = azure_result["prediction"]

        # Stage 2: Generate retention recommendations.
        # RetentionService applies data minimization,
        # input validation and output guardrails.
        retention_result = (
            self.retention_service.recommend(
                customer=customer,
                prediction=prediction,
                force_fallback=force_fallback,
            )
        )

        elapsed = time.perf_counter() - start

        overall_status = (
            "degraded"
            if retention_result["fallback_used"]
            else "success"
        )

        return {
            "status": overall_status,
            "system": (
                "Telecom Churn Prediction and "
                "AI-Powered Retention System"
            ),
            "machine_learning": azure_result,
            "foundation_model": retention_result,
            "execution": {
                "azure_inference_completed": True,
                "foundation_model_used": (
                    not retention_result["fallback_used"]
                ),
                "fallback_used": (
                    retention_result["fallback_used"]
                ),
                "guardrails_passed": (
                    retention_result["guardrails_passed"]
                ),
                "human_approval_required": True,
                "total_response_time_seconds": round(
                    elapsed, 3
                ),
            },
        }


def load_customer(request_path: Path) -> dict:

    with request_path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError(
            "Invalid request structure."
        )

    customers = payload.get("data")

    if (
        not isinstance(customers, list)
        or len(customers) != 1
        or not isinstance(customers[0], dict)
    ):
        raise ValueError(
            "Exactly one customer is required."
        )

    return customers[0]


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Live Azure ML and Gemini "
            "integrated inference."
        )
    )

    parser.add_argument(
        "--request",
        type=Path,
        default=DEFAULT_REQUEST_PATH,
    )

    parser.add_argument(
        "--force-fallback",
        action="store_true",
        help="Simulate foundation model failure.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    try:

        customer = load_customer(args.request)

        service = IntegratedInferenceService()

        result = service.predict_and_recommend(
            customer,
            force_fallback=args.force_fallback,
        )

        print("=" * 70)
        print("INTEGRATED AZURE ML AND GEMINI INFERENCE")
        print("=" * 70)

        print(json.dumps(result, indent=4))

        if args.output:

            args.output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            args.output.write_text(
                json.dumps(result, indent=4),
                encoding="utf-8",
            )

            print(
                f"Results saved to: {args.output}"
            )

        print("=" * 70)
        print(
            "INTEGRATED INFERENCE STATUS:",
            result["status"].upper(),
        )
        print("=" * 70)

        return 0

    except AzureInferenceError as exc:

        print(json.dumps({
            "status": "failed",
            "component": "azure_ml",
            "error": str(exc),
            "foundation_model_invoked": False,
        }, indent=4))

        return 1

    except Exception as exc:

        print(json.dumps({
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": (
                "Integrated inference could not "
                "be completed safely."
            ),
        }, indent=4))

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
