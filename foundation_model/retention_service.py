
import time

from pydantic import ValidationError

from foundation_model.gemini_client import (
    GeminiClient,
    FoundationModelError,
)

from foundation_model.schemas import (
    CustomerContext,
    RetentionRecommendation,
)

from foundation_model.guardrails import (
    GuardrailViolation,
    validate_customer_input,
    validate_foundation_output,
)


def generate_fallback(
    context: CustomerContext,
) -> RetentionRecommendation:

    risk = context.risk_level

    if risk == "High":

        action = {
            "action": (
                "Arrange a proactive customer service review."
            ),
            "rationale": (
                "The machine learning model indicates high "
                "churn risk. A service review may identify "
                "customer concerns and suitable alternatives."
            ),
            "priority": "High",
            "category": "Customer Support",
            "requires_human_approval": True,
        }

    elif risk == "Medium":

        action = {
            "action": (
                "Offer a voluntary service satisfaction review."
            ),
            "rationale": (
                "Proactive engagement may help identify "
                "potential service improvement opportunities."
            ),
            "priority": "Medium",
            "category": "Customer Engagement",
            "requires_human_approval": True,
        }

    else:

        action = {
            "action": (
                "Continue routine customer engagement."
            ),
            "rationale": (
                "The current prediction indicates low churn "
                "risk. Routine engagement may help maintain "
                "customer satisfaction."
            ),
            "priority": "Low",
            "category": "Customer Engagement",
            "requires_human_approval": True,
        }

    result = RetentionRecommendation.model_validate({
        "risk_level": risk,
        "summary": (
            f"The customer has a predicted {risk.lower()} "
            "churn risk. A rule-based recommendation is "
            "provided because the foundation model response "
            "was unavailable or failed validation."
        ),
        "recommendations": [action],
        "disclaimer": (
            "Advisory recommendation only. Human review, "
            "customer consent and applicable business "
            "policies are required."
        ),
    })

    return validate_foundation_output(
        result.model_dump_json(),
        risk,
    )


class RetentionService:

    def __init__(self, client=None):

        self.client = client

    def recommend(
        self,
        customer: dict,
        prediction: dict,
        force_fallback: bool = False,
    ) -> dict:

        start = time.perf_counter()

        # Invalid customer input must be rejected.
        # It must not be passed to Gemini or the fallback.

        context = validate_customer_input(
            customer,
            prediction,
        )

        try:

            if force_fallback:
                raise FoundationModelError(
                    "Simulated foundation model failure."
                )

            client = self.client or GeminiClient()

            generated = client.generate(context)

            validated = validate_foundation_output(
                generated["raw_output"],
                context.risk_level,
            )

            return {
                "status": "success",
                "recommendation_source": "foundation_model",
                "provider": generated["provider"],
                "model": generated["model"],
                "fallback_used": False,
                "guardrails_passed": True,
                "human_approval_required": True,
                "response_time_seconds": generated[
                    "response_time_seconds"
                ],
                "attempts": generated["attempts"],
                "result": validated.model_dump(),
            }

        except (
            FoundationModelError,
            GuardrailViolation,
            ValidationError,
        ) as exc:

            fallback = generate_fallback(context)

            return {
                "status": "degraded",
                "recommendation_source": "rule_based_fallback",
                "provider": None,
                "model": None,
                "fallback_used": True,
                "fallback_reason": type(exc).__name__,
                "guardrails_passed": True,
                "human_approval_required": True,
                "response_time_seconds": round(
                    time.perf_counter() - start, 3
                ),
                "result": fallback.model_dump(),
            }
