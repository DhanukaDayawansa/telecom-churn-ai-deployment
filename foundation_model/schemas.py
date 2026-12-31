
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class CustomerContext(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    churn_probability: float = Field(ge=0, le=1)
    risk_level: Literal["Low", "Medium", "High"]

    tenure: int = Field(ge=0, le=1200)
    monthly_charges: float = Field(ge=0)

    contract: Literal[
        "Month-to-month",
        "One year",
        "Two year",
    ]

    internet_service: Literal[
        "DSL",
        "Fiber optic",
        "No",
    ]

    tech_support: Literal[
        "Yes",
        "No",
        "No internet service",
    ]

    @model_validator(mode="after")
    def validate_risk_level(self):
        probability = self.churn_probability

        if probability >= 0.70:
            expected = "High"
        elif probability >= 0.40:
            expected = "Medium"
        else:
            expected = "Low"

        if self.risk_level != expected:
            raise ValueError(
                "Risk level does not match churn probability."
            )

        return self


class RetentionAction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    action: str = Field(
        min_length=5,
        max_length=200,
    )

    rationale: str = Field(
        min_length=10,
        max_length=600,
    )

    priority: Literal["Low", "Medium", "High"]

    category: Literal[
        "Plan Review",
        "Contract Review",
        "Customer Support",
        "Service Improvement",
        "Loyalty",
        "Customer Engagement",
    ]

    requires_human_approval: bool = Field(strict=True)

    @model_validator(mode="after")
    def validate_human_approval(self):
        if self.requires_human_approval is not True:
            raise ValueError(
                "Human approval is mandatory."
            )

        return self


class RetentionRecommendation(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    risk_level: Literal["Low", "Medium", "High"]

    summary: str = Field(
        min_length=10,
        max_length=800,
    )

    recommendations: list[RetentionAction] = Field(
        min_length=1,
        max_length=3,
    )

    disclaimer: str = Field(
        min_length=10,
        max_length=500,
    )
