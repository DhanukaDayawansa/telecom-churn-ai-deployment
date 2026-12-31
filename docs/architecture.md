
# System Architecture

## Telecom Churn Prediction and AI-Powered Retention Recommendation System

Student Registration Number: 268319H

## 1. Solution Overview

The system implements an end-to-end applied AI deployment
solution combining predictive machine learning, automated
cloud deployment, managed generative AI and an interactive
decision-support application.

Microsoft Azure Machine Learning provides model training,
experiment tracking, model registration and authenticated
online inference.

Google Gemini provides contextual customer retention
recommendations using validated and minimized customer
information.

A Streamlit frontend integrates both services through a
Python inference backend.

## 2. End-to-End Architecture

```mermaid
flowchart TD

    subgraph DEV["Source Control and CI/CD"]
        A[GitHub Repository]
        B[Training Workflow]
        C[Separate Deployment Workflow]
        A --> B
        A --> C
    end

    subgraph TRAIN["Azure ML Training"]
        D[Registered Telecom Dataset v1]
        E[Data Validation]
        F[Preprocessing]
        G[Candidate Model Training]
        H[MLflow Experiment Tracking]
        I[Model Evaluation]
        J{Automated Quality Gate}
        K[Reject Model]
        L[Approved Model Registry]

        D --> E
        E --> F
        F --> G
        G --> H
        G --> I
        I --> J
        J -->|Failed| K
        J -->|Passed| L
    end

    B -->|GitHub OIDC| E

    subgraph DEPLOY["Azure ML Deployment"]
        M[Model Eligibility Verification]
        N[Authenticated Managed Online Endpoint]
        O[Gradient Boosting Model v2]

        M --> N
        N --> O
    end

    C -->|GitHub OIDC| M
    L --> M

    subgraph APP["Interactive Decision Support Application"]
        P[Streamlit User Interface]
        Q[Python Integrated Inference Backend]
        R[Azure Inference Client]
        S[Live Churn Prediction]
        T[Input Validation and Data Minimization]
        U[Gemini API Client]
        V[JSON Output Validation and Guardrails]
        W[Rule-Based Fallback]
        X[Integrated Inference Response]
        Y[Human Review Required]
        Z[Safe Error Response]

        P --> Q
        Q --> R
        S --> T
        T --> U
        V -->|Valid| X
        V -->|Invalid| W
        U -->|Provider Failure| W
        Q -->|Simulated Failure| W
        W --> X
        X --> P
        X --> Y
        R -->|Inference Failure| Z
        Z --> P
    end

    R -->|Authenticated HTTPS Request| N
    O --> S

    subgraph FM["Managed Foundation Model"]
        AA[Google Gemini 3.5 Flash-Lite]
    end

    U -->|Minimized Customer Context| AA
    AA -->|JSON Response| V
```

## 3. Technology Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit 1.69.0 |
| Application backend | Python |
| Source control | Git and GitHub |
| CI/CD | GitHub Actions |
| Cloud ML platform | Microsoft Azure ML |
| Training infrastructure | Azure CPU Compute Cluster |
| Machine learning | Scikit-learn |
| Selected algorithm | Gradient Boosting |
| Experiment tracking | MLflow |
| Model registry | Azure ML Model Registry |
| Model serving | Azure ML Managed Online Endpoint |
| Workflow authentication | GitHub OIDC |
| Endpoint authentication | Azure ML endpoint key |
| Foundation model | Google Gemini 3.5 Flash-Lite |
| Foundation model SDK | Google GenAI |
| Schema validation | Pydantic |
| Automated testing | Pytest |

## 4. Machine Learning Architecture

The IBM Telco Customer Churn dataset contains 7,043
customer records and 21 original columns.

Customer identifiers are excluded from model features.
The remaining 19 predictive features are processed using
numerical and categorical preprocessing pipelines.

The dataset is divided into stratified training and
testing partitions using an 80:20 ratio.

Three candidate algorithms are evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

Gradient Boosting is selected using cross-validation
ROC-AUC performance.

### Held-Out Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 80.62% |
| ROC-AUC | 84.34% |
| Precision | 67.35% |
| Recall | 52.41% |
| F1-score | 58.95% |

The model demonstrates useful predictive performance,
although recall indicates that a substantial proportion
of actual churn cases remain undetected.

## 5. Automated Training and Quality Control

The Azure ML training pipeline contains three principal
components:

1. Data validation.
2. Model training and evaluation.
3. Automated model quality gate.

The quality gate evaluates the trained model against
configured performance thresholds.

| Metric | Minimum Threshold |
|---|---:|
| Accuracy | 0.80 |
| ROC-AUC | 0.82 |
| Precision | 0.60 |
| Recall | 0.50 |
| F1-score | 0.55 |

Models satisfying all required thresholds are eligible
for registration.

Models failing the quality gate are rejected and
prevented from progressing to registration.

A deliberately stricter test policy was used to
demonstrate rejection and registration prevention.

The standard thresholds were selected for the academic
prototype after observing model performance. They do not
represent independently established production acceptance
criteria.

## 6. CI/CD and Deployment Architecture

Training and deployment are implemented as separate
GitHub Actions workflows.

### Training Workflow

- Authenticates to Azure using OIDC.
- Submits the Azure ML training pipeline.
- Monitors pipeline completion.
- Verifies quality gate approval.
- Validates approved artifact integrity.
- Registers an approved model version.
- Preserves execution evidence.

### Deployment Workflow

- Accepts a selected registered model version.
- Verifies model approval metadata.
- Validates the originating training pipeline.
- Checks quality gate results and artifact integrity.
- Creates the managed online endpoint and deployment.
- Performs authenticated inference verification.
- Assigns endpoint traffic to the verified deployment.

The deployed model is telecom-churn-model version 2.

The endpoint uses key-based authentication and HTTPS.

The current deployment workflow protects the existing
blue deployment from unintended replacement.

## 7. Foundation Model Architecture

The integrated inference service obtains a live churn
prediction from Azure ML before invoking Google Gemini.

Only the following seven validated context fields are
provided to the foundation model:

1. Churn probability.
2. Risk classification.
3. Customer tenure.
4. Monthly charges.
5. Contract type.
6. Internet service.
7. Technical support availability.

Direct customer identifiers and unnecessary customer
attributes are excluded.

Gemini generates contextual retention recommendations
using JSON response mode.

The application performs strict local Pydantic schema
validation and additional safety checks before returning
the generated recommendations.

The foundation model does not calculate churn probability
or replace the predictive machine learning model.

## 8. Frontend and Backend Integration

The Streamlit application provides an interactive
interface for entering synthetic customer profiles.

The frontend invokes the existing Python integrated
inference backend without duplicating the machine
learning or foundation model logic.

The interface displays:

- Customer profile input fields.
- Churn and retention probabilities.
- Customer risk classification.
- AI-generated retention recommendations.
- Recommendation priorities and rationales.
- Human review requirements.
- Cloud service execution information.
- Model version and inference latency.
- Safety validation status.
- Downloadable JSON execution evidence.
- Simulated foundation model failure controls.

The frontend runs locally while communicating with
live managed cloud services.

## 9. Security and Responsible AI

The prototype implements:

- GitHub OIDC authentication.
- Authenticated Azure ML inference.
- Environment-variable-based credential management.
- Foundation model context minimization.
- Pattern-based PII detection.
- Prompt injection detection.
- Structured input validation.
- Strict local output schema validation.
- Unsafe output detection.
- Mandatory human approval fields.
- Safe error handling.
- Rule-based fallback recommendations.

Recommendations are advisory and do not automatically
execute customer-facing business decisions.

The application distinguishes predictive estimates
from causal explanations.

## 10. Fault Tolerance

If Gemini is unavailable or returns invalid output,
the application generates validated rule-based
retention recommendations.

Azure ML predictions remain available when only the
foundation model component fails.

If Azure ML inference fails, the integrated application
returns a safe error instead of inventing a prediction.

The Streamlit application includes a controlled
simulation mode that bypasses Gemini to demonstrate
fallback behaviour.

## 11. Verified Testing and Execution

| Verification Category | Passed | Total |
|---|---:|---:|
| Automated guardrail tests | 33 | 33 |
| Automated foundation model service tests | 13 | 13 |
| End-to-end integration assertions | 13 | 13 |
| Live Azure endpoint security checks | 7 | 7 |
| Total backend checks | 66 | 66 |

The 46 automated pytest tests were rerun following
frontend integration and all passed.

Additional manual frontend demonstrations verified
successful live inference and simulated foundation
model failure recovery.

### Live Frontend Demonstration

| Metric | Observed Result |
|---|---|
| Churn probability | 79.18% |
| Retention probability | 20.82% |
| Risk classification | High |
| Model version | 2 |
| Live execution time | 4.02 seconds |
| Foundation model | Live Google Gemini |

### Simulated Failure Demonstration

| Verification | Observed Result |
|---|---|
| Azure ML inference | Successful |
| Azure inference latency | 1.593 seconds |
| Rule-based fallback | Activated |
| Output guardrails | Passed |
| Human review | Required |

## 12. Model Versioning and Rollback

The Azure ML registry contains model versions 1 and 2.

Version 2 is the active deployed model.

Version 1 is retained as a potential rollback candidate.

Rollback requires deployment validation, traffic
management and compatibility verification with the
integrated inference client.

A live rollback has not been performed.

See rollback.md for the proposed rollback procedure.

## 13. Architectural Limitations

The implementation is an academic prototype rather than
a production-certified telecommunications application.

The frontend is locally hosted and does not implement
production user authentication or authorization.

The foundation model uses JSON response mode followed
by strict local schema validation rather than
provider-enforced schema validation.

Pattern-based guardrails cannot guarantee detection of
every possible malicious or unsafe input and output.

Human approval is represented as a mandatory
recommendation requirement rather than a complete
operational approval workflow.

Model performance thresholds and risk classifications
are prototype configuration decisions.

The cross-cloud architecture introduces an external
service dependency and requires further privacy,
governance and provider eligibility assessment.

Production deployment would require additional
monitoring, drift detection, security hardening,
fairness evaluation, operational approval controls
and business acceptance testing.
