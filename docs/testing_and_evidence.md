
# Testing, Validation and Implementation Evidence

## 1. Testing Objectives

The testing strategy verifies the functionality,
reliability, security and deployment behaviour of the
Telecom Retention Intelligence application.

Testing covers machine learning performance, automated
training, model quality control, authenticated inference,
foundation model integration, safety guardrails and
frontend functionality.

## 2. Dataset Validation

| Validation | Observed Result |
|---|---|
| Total records | 7,043 |
| Original columns | 21 |
| Duplicate records | 0 |
| Duplicate customer identifiers | 0 |
| Invalid or missing TotalCharges values | 11 |
| Churn rate | 26.54% |
| Dataset validation | Passed with preprocessing required |

## 3. Machine Learning Evaluation

Three candidate machine learning algorithms were evaluated.

| Algorithm | Cross-Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.8461 |
| Random Forest | 0.8214 |
| Gradient Boosting | 0.8477 |

Gradient Boosting was selected based on cross-validation
ROC-AUC performance.

### Held-Out Test Results

| Metric | Observed | Minimum Required | Status |
|---|---:|---:|---|
| Accuracy | 0.8062 | 0.80 | Passed |
| ROC-AUC | 0.8434 | 0.82 | Passed |
| Precision | 0.6735 | 0.60 | Passed |
| Recall | 0.5241 | 0.50 | Passed |
| F1-score | 0.5895 | 0.55 | Passed |

The minimum thresholds represent prototype quality
criteria selected after observing model performance.

### Confusion Matrix

| Actual / Predicted | Retained | Churned |
|---|---:|---:|
| Retained | 940 | 95 |
| Churned | 178 | 196 |

The model correctly classified 1,136 of 1,409 held-out
customer records.

The model missed 178 actual churn cases, indicating
that recall improvement remains a future priority.

## 4. Automated Training Pipeline Verification

| Test | Expected Behaviour | Result |
|---|---|---|
| Dataset validation | Validate registered dataset | Passed |
| Cloud preprocessing | Prepare model features | Passed |
| Cloud model training | Train candidate models | Passed |
| Experiment tracking | Record evaluation metrics | Passed |
| Standard quality gate | Approve qualifying model | Passed |
| Strict quality gate | Reject model | Passed |
| Artifact integrity | Verify model checksum | Passed |
| Model registration | Register approved artifacts | Passed |
| Failed gate registration prevention | Block registration | Passed |

An initial cloud training failure caused by MLflow
package metadata compatibility was identified and
corrected.

Subsequent cloud training completed successfully.

## 5. CI/CD Verification

### Training Workflow

| Verification | Result |
|---|---|
| GitHub OIDC authentication | Passed |
| Azure ML pipeline submission | Passed |
| Pipeline completion monitoring | Passed |
| Quality gate verification | Passed |
| Model artifact integrity | Passed |
| Approved model registration | Passed |
| Strict policy rejection | Passed |
| Registration prevention | Passed |

### Deployment Workflow

| Verification | Result |
|---|---|
| Separate deployment workflow | Implemented |
| Registered model verification | Passed |
| Approval metadata verification | Passed |
| Artifact integrity verification | Passed |
| Endpoint provisioning | Passed |
| Model deployment | Passed |
| Authenticated inference | Passed |
| Traffic allocation | 100% blue |

Initial identity, model version numbering and Azure
resource provider configuration issues were corrected
during implementation.

The final deployed model is telecom-churn-model version 2.

## 6. Automated Guardrail Tests

File:

    tests/test_guardrails.py

| Test category | Passed |
|---|---:|
| Context validation and minimization | 5 |
| PII detection | 4 |
| Prompt injection detection | 6 |
| Invalid input and probability validation | 7 |
| Output validation and safety | 11 |
| Total | 33 |

The tests verify rejection of invalid inputs,
unauthorized fields, detected PII, prompt injection,
unsafe recommendations and invalid output schemas.

## 7. Foundation Model Service Tests

File:

    tests/test_foundation_model.py

Thirteen automated tests verify:

- Successful foundation model response handling.
- Minimized customer context transmission.
- Simulated provider failure recovery.
- Forced fallback execution.
- Invalid JSON response handling.
- Risk classification mismatch handling.
- Unsafe output rejection.
- PII output rejection.
- Mandatory human approval.
- Malicious input prevention.
- Low-risk fallback.
- Medium-risk fallback.
- High-risk fallback.

All 13 tests passed.

Provider behaviour in these automated tests is mocked
or simulated where appropriate.

Separate live Gemini executions verify actual provider
connectivity and response generation.

## 8. Automated Regression Testing

Execute:

    python -m pytest tests -q

Final observed result following frontend integration:

    46 passed in 1.38s

Additional verification:

    python -m py_compile app.py
    python -m pip check

Results:

- Application compilation completed successfully.
- No broken Python requirements were found.

## 9. Live Azure Endpoint Security Testing

| Test | Expected Outcome | Observed |
|---|---|---|
| Valid authenticated request | Successful inference | HTTP 200 |
| Missing authentication | Access denied | HTTP 403 |
| Invalid authentication key | Access denied | HTTP 401 |
| Missing required feature | Validation rejection | HTTP 424 |
| Negative monthly charges | Validation rejection | HTTP 424 |
| Unexpected input field | Validation rejection | HTTP 424 |
| Empty input data | Validation rejection | HTTP 424 |

For the four invalid model input tests, Azure ML
returned HTTP 424 with an underlying model response
status of HTTP 400.

The verification procedure was corrected to recognize
this Azure ML response wrapping behaviour.

All seven endpoint security checks passed.

## 10. End-to-End Integration Testing

Thirteen integration assertions were executed to verify:

- Successful live integrated inference.
- Correct deployed model version.
- Live Azure ML execution.
- Live Gemini execution.
- Absence of fallback during successful generation.
- Successful safety validation.
- Degraded status during simulated failure.
- Continued Azure ML inference during fallback.
- Rule-based fallback activation.
- Gemini bypass during forced fallback.
- Safety validation during fallback.
- Consistent machine learning prediction.
- Mandatory human approval requirements.

All 13 integration assertions passed.

These assertions were executed separately from the
46-test pytest suite.

## 11. Consolidated Backend Verification

| Verification category | Passed | Total |
|---|---:|---:|
| Automated guardrail tests | 33 | 33 |
| Automated foundation model tests | 13 | 13 |
| Integration assertions | 13 | 13 |
| Live endpoint security checks | 7 | 7 |
| Total | 66 | 66 |

The 66 checks represent different verification methods.
They must not be interpreted as 66 pytest test cases.

## 12. Live Streamlit Application Verification

The frontend was integrated with the existing Python
backend and tested against live managed cloud services.

### Normal Live Execution

| Verification | Observed Result |
|---|---|
| Azure ML inference | Successful |
| Foundation model execution | Successful |
| Churn probability | 79.18% |
| Retention probability | 20.82% |
| Risk classification | High |
| End-to-end latency | 4.02 seconds |
| Recommendation source | Live Google Gemini |

### Simulated Foundation Model Failure

| Verification | Observed Result |
|---|---|
| Azure ML inference | Successful |
| Model version | 2 |
| Azure inference latency | 1.593 seconds |
| Foundation model fallback | Activated |
| Output guardrails | Passed |
| Human review requirement | Maintained |

The simulated failure bypasses Gemini and demonstrates
graceful degradation without requiring an actual
external provider outage.

### Frontend Presentation

An initial colour contrast issue was corrected using
a dedicated Streamlit light-theme configuration.

The final dashboard provides readable customer input
fields, prediction metrics, recommendation panels,
execution diagnostics and safety information.

## 13. Implementation Evidence Index

The following filenames identify the intended
implementation evidence collected during development.

Only available, verified and sanitized evidence
should be included in the final submission.

| Evidence reference | Description |
|---|---|
| 01_azure_workspace_deployment.png | Azure ML workspace |
| 02_compute_cluster_created.png | Training compute cluster |
| 09_azure_pipeline_completed_successfully.png | Successful cloud pipeline |
| 20_azure_quality_gate_rejection.png | Quality gate rejection |
| 22_approved_model_integrity_verification.png | Artifact integrity |
| 23_azure_model_registration_success.png | Model registration |
| 32_azure_active_endpoint_verified.png | Active endpoint |
| 46_end_to_end_inference_success.png | Integrated inference |
| 47_integrated_foundation_model_failure_recovery.png | Simulated recovery |
| 48_automated_integration_validation_passed.png | Integration assertions |
| 50_automated_guardrail_security_tests.png | Guardrail test results |
| 51_foundation_model_service_tests.png | Foundation model tests |
| 52_complete_automated_test_suite.png | Complete pytest results |
| 53b_azure_endpoint_security_tests_verified.png | Live security tests |
| 54_final_safe_integrated_inference.png | Final integrated execution |
| 55_github_security_and_testing_commit.png | Security implementation commit |
| 58_streamlit_gemini_recommendations.png | Frontend recommendations |
| 60_streamlit_fallback_demonstration.png | Frontend failure recovery |
| 61_streamlit_fallback_recommendations.png | Fallback recommendations |
| 62_github_streamlit_ui_commit.png | Frontend GitHub commit |

The evidence directory must be checked against this
index before submission.

Screenshots containing API keys, access tokens,
credentials or sensitive information must be excluded.

## 14. GitHub Implementation History

| Commit | Implementation |
|---|---|
| 1a10b76 | Project structure and dependencies |
| 5b082ae | Project proposal |
| 3f480aa | Dataset documentation and validation |
| b211c35 | Preprocessing and model training |
| 28ce620 | Automated Azure ML training pipeline |
| 78d9f35 | Approved model registration |
| 4ede605 | Secure automated training workflow |
| e14948c | OIDC authentication correction |
| f8174cc | Live foundation model integration |
| e5c0d28 | Automated security tests and safety |
| 0852586 | Interactive Streamlit application |

This table identifies selected verified implementation
commits rather than the complete repository history.

The complete development history is available through:

    git log --oneline

## 15. Testing Limitations

The testing scope is appropriate for an academic
prototype but does not establish production readiness.

The following activities remain outside the verified
implementation scope:

- Large-scale production load testing.
- Long-term model drift monitoring.
- Comprehensive adversarial security testing.
- Formal fairness and bias assessment.
- Operational human approval workflows.
- Independent production acceptance testing.
- Live blue-green model rollback execution.

## 16. Conclusion

The project demonstrates successful automated cloud
training, quality-controlled model registration,
authenticated deployment, live foundation model
integration, security validation, failure recovery
and interactive frontend execution.

All 66 recorded backend checks passed, together with
successful manual frontend demonstrations.
