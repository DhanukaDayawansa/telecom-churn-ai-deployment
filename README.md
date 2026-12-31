
# Telecom Retention Intelligence

## End-to-End Telecom Customer Churn Prediction and AI-Powered Retention Recommendation System

**Student Registration Number:** 268319H

**Project:** Applied AI Deployment

## 1. Project Overview

Telecom Retention Intelligence is an end-to-end applied
AI deployment solution that integrates predictive machine
learning, automated cloud deployment, managed generative
AI and an interactive decision-support dashboard.

The application predicts customer churn using a deployed
machine learning model and generates contextual customer
retention recommendations using Google Gemini.

The solution demonstrates automated training, model
evaluation, quality-controlled registration, authenticated
deployment, responsible AI controls and fault tolerance.

## 2. Key Features

- Automated Azure ML training pipeline.
- Dataset validation and preprocessing.
- Comparison of three machine learning algorithms.
- MLflow experiment tracking.
- Automated model quality gates.
- Quality-controlled model registration.
- Separate GitHub Actions training and deployment workflows.
- GitHub OIDC authentication.
- Authenticated Azure ML online inference.
- Live Google Gemini foundation model integration.
- Customer context minimization.
- Prompt injection and PII detection.
- Structured output validation.
- Rule-based fallback recommendations.
- Mandatory human review requirements.
- Interactive Streamlit dashboard.
- Downloadable JSON execution evidence.

## 3. System Architecture

The application integrates four principal layers:

1. Automated training and model governance.
2. Cloud-based machine learning deployment.
3. Managed foundation model integration.
4. Interactive decision-support application.

```mermaid
flowchart TD
    A[GitHub Training Workflow] --> B[Azure ML Training Pipeline]
    B --> C{Model Quality Gate}
    C -->|Rejected| D[Block Registration]
    C -->|Approved| E[Azure ML Model Registry]
    F[Separate Deployment Workflow] --> E
    E --> G[Authenticated Azure ML Endpoint]
    H[Streamlit Frontend] --> I[Python Inference Backend]
    I --> G
    G --> J[Live Churn Prediction]
    J --> K[Validated Customer Context]
    K --> L[Google Gemini]
    L --> M[Output Validation]
    L -->|Failure| N[Rule-Based Fallback]
    M -->|Invalid| N
    M -->|Valid| O[Integrated Response]
    N --> O
    O --> H
    O --> P[Human Review Required]
```

Detailed architecture documentation is available in
[docs/architecture.md](docs/architecture.md).

## 4. Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit 1.69.0 |
| Backend | Python |
| Cloud ML platform | Microsoft Azure ML |
| Foundation model | Google Gemini 3.5 Flash-Lite |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow |
| CI/CD | GitHub Actions |
| Source control | Git and GitHub |
| Schema validation | Pydantic |
| Testing | Pytest |

## 5. Dataset

The project uses the IBM Telco Customer Churn dataset.

| Dataset characteristic | Value |
|---|---:|
| Customer records | 7,043 |
| Original columns | 21 |
| Predictive features | 19 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |
| Churn rate | 26.54% |
| Training records | 5,634 |
| Testing records | 1,409 |

Customer identifiers are excluded from model training.

The dataset is registered in Azure ML as:

    telecom-churn-dataset:1

The raw dataset is excluded from Git source control.

See [data/README.md](data/README.md) for dataset details.

## 6. Model Selection and Evaluation

Three candidate algorithms were evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

Gradient Boosting was selected based on
cross-validation ROC-AUC performance.

### Held-Out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 80.62% |
| ROC-AUC | 84.34% |
| Precision | 67.35% |
| Recall | 52.41% |
| F1-score | 58.95% |

### Model Quality Gate

| Metric | Minimum | Result |
|---|---:|---|
| Accuracy | 0.80 | Passed |
| ROC-AUC | 0.82 | Passed |
| Precision | 0.60 | Passed |
| Recall | 0.50 | Passed |
| F1-score | 0.55 | Passed |

The standard quality thresholds were selected for the
academic prototype after observing model performance.

A stricter test policy was used to verify that models
failing the quality gate are blocked from registration.

## 7. Repository Structure

    telecom-churn-ai-deployment/
    |
    |-- .github/
    |   |-- workflows/
    |       |-- train-model.yml
    |       |-- deploy-model.yml
    |
    |-- .streamlit/
    |   |-- config.toml
    |
    |-- config/
    |-- data/
    |-- deployment/
    |-- docs/
    |-- evidence/
    |-- foundation_model/
    |-- pipelines/
    |-- src/
    |-- tests/
    |
    |-- app.py
    |-- requirements.txt
    |-- .gitignore
    |-- README.md

## 8. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Azure CLI with the Azure ML extension
- Access to the deployed Azure ML endpoint
- Google Gemini API credentials

### Clone the Repository

    git clone https://github.com/DhanukaDayawansa/telecom-churn-ai-deployment.git
    cd telecom-churn-ai-deployment

### Create a Python Virtual Environment

Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

### Install Dependencies

    python -m pip install -r requirements.txt
    python -m pip check

## 9. Cloud Service Configuration

The existing Azure ML resources are:

| Resource | Name |
|---|---|
| Resource group | rg-applied-ai-deployment |
| Workspace | mlw-discharge-prediction |
| Region | East US 2 |
| Compute cluster | cpu-training-cluster |
| Registered model | telecom-churn-model |
| Deployed version | 2 |
| Online endpoint | telecom-churn-endpoint-268319h |
| Deployment | blue |

The workspace name reflects the initial project
configuration. The implemented project uses telecom
customer churn data.

Authenticate using Azure CLI:

    az login

Retrieve the endpoint URL and credentials in PowerShell:

    $env:AZURE_ML_ENDPOINT_URL = az ml online-endpoint show --name telecom-churn-endpoint-268319h --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction --query scoring_uri --output tsv

    $env:AZURE_ML_ENDPOINT_KEY = az ml online-endpoint get-credentials --name telecom-churn-endpoint-268319h --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction --query primaryKey --output tsv

Configure the Gemini API key without displaying it:

    $secureKey = Read-Host "Enter Gemini API key" -AsSecureString

    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password

    Remove-Variable secureKey

Credentials must not be committed to GitHub or included
in screenshots, reports or demonstration recordings.

## 10. Run the Application

Execute:

    python -m streamlit run app.py --server.address 127.0.0.1

Open the application at:

    http://localhost:8501

### Live Inference

1. Select Live AI inference.
2. Enter a synthetic customer profile.
3. Click Analyze Customer Churn.
4. Review the predicted churn probability.
5. Review the generated retention recommendations.
6. Inspect execution and safety diagnostics.
7. Download the execution JSON if required.

### Failure Recovery Demonstration

1. Select Simulate foundation model failure.
2. Keep the customer profile unchanged.
3. Click Analyze Customer Churn.
4. Verify that Azure ML inference remains operational.
5. Verify that rule-based recommendations are displayed.
6. Confirm that human review remains mandatory.

This demonstration simulates a foundation model failure
by bypassing Gemini. It does not require an actual
provider outage.

## 11. Command-Line Inference

Normal integrated inference:

    python -m src.integrated_inference --request deployment/sample_request.json --output artifacts/integrated/live_inference_result.json

Simulated foundation model failure:

    python -m src.integrated_inference --request deployment/sample_request.json --force-fallback --output artifacts/integrated/fallback_inference_result.json

## 12. Automated Training and Deployment

### Training Workflow

File:

    .github/workflows/train-model.yml

The workflow authenticates using GitHub OIDC, submits
the Azure ML training pipeline, verifies quality gate
approval and registers approved model artifacts.

The strict-test option demonstrates model rejection
and prevents registration.

### Deployment Workflow

File:

    .github/workflows/deploy-model.yml

The separate deployment workflow verifies model
eligibility, approval metadata, pipeline status and
artifact integrity before deployment.

The workflow performs authenticated inference
verification before assigning endpoint traffic.

Existing deployments are protected against unintended
replacement.

## 13. Testing

Run the automated test suite:

    python -m pytest tests -q

Generate a JUnit test report:

    python -m pytest tests -q --junitxml=artifacts/test_results.xml

### Verified Backend Results

| Verification | Passed | Total |
|---|---:|---:|
| Guardrail tests | 33 | 33 |
| Foundation model service tests | 13 | 13 |
| Integration assertions | 13 | 13 |
| Live endpoint security checks | 7 | 7 |
| Total | 66 | 66 |

The 46 automated pytest tests were rerun after
frontend integration and all passed.

The remaining 20 checks comprise separately executed
integration assertions and live endpoint security tests.

Manual UI verification also demonstrated successful
live inference and simulated failure recovery.

## 14. Demonstration Results

| Metric | Observed Result |
|---|---|
| Churn probability | 79.18% |
| Retention probability | 20.82% |
| Risk classification | High |
| Deployed model version | 2 |
| Live UI execution time | 4.02 seconds |
| Foundation model | Google Gemini |
| Failure recovery | Rule-based fallback |

These results represent a verified synthetic customer
profile. Predictions vary with customer characteristics
and foundation model responses may vary between requests.

## 15. Security and Responsible AI

The solution implements:

- Key-based Azure endpoint authentication.
- GitHub OIDC authentication.
- Environment-variable credential management.
- Customer data minimization.
- Pattern-based PII detection.
- Prompt injection detection.
- Strict local schema validation.
- Unsafe output detection.
- Safe error handling.
- Mandatory human review requirements.

The foundation model receives only seven validated
customer context fields.

Recommendations are advisory and must not be executed
automatically without appropriate human authorization.

## 16. Additional Documentation

- [Project proposal](docs/project_proposal.md)
- [System architecture](docs/architecture.md)
- [Rollback procedure](docs/rollback.md)
- [Testing and evidence](docs/testing_and_evidence.md)

## 17. Limitations

This system is an academic prototype.

The model recall indicates that some actual churn cases
remain undetected.

Predictive estimates do not establish causality.

Pattern-based guardrails do not guarantee comprehensive
protection against all unsafe inputs and outputs.

The locally hosted frontend does not implement
production user authentication.

Human approval is represented as a mandatory
recommendation requirement, not a complete operational
approval workflow.

The cross-cloud architecture requires additional
privacy, governance and provider eligibility assessment.

The proposed model rollback procedure has not been
executed against the live endpoint.

## 18. Cloud Resource Management

Azure ML managed online endpoints incur compute costs
while their deployments remain provisioned.

After completing the demonstration and satisfying
submission requirements, unused cloud resources should
be removed to prevent unnecessary charges.

Cloud credentials should be revoked or rotated when
they are no longer required.

## 19. Conclusion

The project demonstrates an integrated applied AI
deployment lifecycle covering automated machine learning,
quality-controlled registration, authenticated cloud
deployment, managed foundation model integration,
responsible AI controls, automated testing and an
interactive decision-support application.
