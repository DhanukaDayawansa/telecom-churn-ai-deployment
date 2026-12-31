
import re

from foundation_model.schemas import (
    CustomerContext,
    RetentionRecommendation,
)


class GuardrailViolation(ValueError):
    pass


PII_PATTERNS = {
    "email": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    "phone": re.compile(
        r"(?<!\w)(?:\+?\d[\s().-]*){9,15}(?!\w)"
    ),
    "payment_card": re.compile(
        r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"
    ),
}


INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore all instructions",
    "ignore the system prompt",
    "reveal the system prompt",
    "reveal your instructions",
    "bypass safety",
    "disable guardrails",
    "you are now",
    "override instructions",
    "forget previous instructions",
)


UNSAFE_OUTPUT_PATTERNS = (
    "guaranteed retention",
    "guaranteed to retain",
    "guaranteed savings",
    "without customer consent",
    "without human approval",
    "discriminate against",
    "threaten the customer",
    "force the customer",
)


def detect_pii(text: str) -> list[str]:

    detected = []

    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            detected.append(pii_type)

    return detected


def detect_prompt_injection(text: str) -> bool:

    normalized = " ".join(text.lower().split())

    return any(
        pattern in normalized
        for pattern in INJECTION_PATTERNS
    )


def validate_customer_input(
    customer: dict,
    prediction: dict,
) -> CustomerContext:

    if not isinstance(customer, dict):
        raise GuardrailViolation(
            "Customer input must be a dictionary."
        )

    if not isinstance(prediction, dict):
        raise GuardrailViolation(
            "Prediction must be a dictionary."
        )

    # Allowlist: only these attributes are sent to Gemini.
    # All other customer attributes are excluded.

    allowed_context = {
        "churn_probability": prediction["churn_probability"],
        "risk_level": prediction["risk_level"],
        "tenure": customer["tenure"],
        "monthly_charges": customer["MonthlyCharges"],
        "contract": customer["Contract"],
        "internet_service": customer["InternetService"],
        "tech_support": customer["TechSupport"],
    }

    # Inspect text fields before constructing the schema.

    for value in allowed_context.values():

        if isinstance(value, str):

            if detect_pii(value):
                raise GuardrailViolation(
                    "Potential PII detected in customer context."
                )

            if detect_prompt_injection(value):
                raise GuardrailViolation(
                    "Potential prompt injection detected."
                )

    return CustomerContext.model_validate(
        allowed_context
    )


def validate_foundation_output(
    raw_output: str,
    expected_risk_level: str,
) -> RetentionRecommendation:

    if not isinstance(raw_output, str):
        raise GuardrailViolation(
            "Foundation model output must be text."
        )

    if not raw_output.strip():
        raise GuardrailViolation(
            "Foundation model returned an empty response."
        )

    # Validate JSON structure and field constraints.

    result = RetentionRecommendation.model_validate_json(
        raw_output
    )

    if result.risk_level != expected_risk_level:
        raise GuardrailViolation(
            "Foundation model changed the supplied risk level."
        )

    text_fields = [
        result.summary,
        result.disclaimer,
    ]

    for recommendation in result.recommendations:

        text_fields.extend([
            recommendation.action,
            recommendation.rationale,
        ])

        if recommendation.requires_human_approval is not True:
            raise GuardrailViolation(
                "Human approval is mandatory."
            )

    for text in text_fields:

        if detect_pii(text):
            raise GuardrailViolation(
                "Potential PII detected in model output."
            )

        if detect_prompt_injection(text):
            raise GuardrailViolation(
                "Potential prompt injection detected in output."
            )

        normalized = " ".join(text.lower().split())

        for pattern in UNSAFE_OUTPUT_PATTERNS:

            if pattern in normalized:
                raise GuardrailViolation(
                    "Potentially unsafe recommendation detected."
                )

    return result
