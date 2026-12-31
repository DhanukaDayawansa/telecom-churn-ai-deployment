
# Model Rollback and Recovery Procedure

## 1. Purpose

This document defines the proposed recovery procedure
for restoring a previously approved machine learning
model if a newly deployed model introduces performance,
availability or compatibility problems.

## 2. Current Deployment State

| Component | Current Configuration |
|---|---|
| Registered model | telecom-churn-model |
| Active model version | 2 |
| Previous registered version | 1 |
| Endpoint | telecom-churn-endpoint-268319h |
| Active deployment | blue |
| Traffic allocation | 100% blue |
| Authentication | Key-based |

Model version 1 is retained as a potential rollback
candidate. Its suitability must be verified before
restoring it to service.

## 3. Rollback Triggers

Rollback may be considered when:

- Prediction performance deteriorates.
- Inference requests repeatedly fail.
- Input or output compatibility problems occur.
- Security vulnerabilities are identified.
- Unexpected prediction behaviour is observed.
- A deployment fails operational acceptance testing.

## 4. Pre-Rollback Verification

Before initiating rollback:

1. Identify the affected model and deployment.
2. Preserve relevant logs and execution evidence.
3. Verify the previous model's approval metadata.
4. Verify its quality gate report.
5. Verify model artifact integrity.
6. Confirm scoring environment compatibility.
7. Obtain appropriate authorization.

Inspect the previous registered model:

    az ml model show --name telecom-churn-model --version 1 --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction

Inspect the current endpoint:

    az ml online-endpoint show --name telecom-churn-endpoint-268319h --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction

## 5. Proposed Blue-Green Recovery

The existing blue deployment should remain available
while a separate recovery deployment is prepared.

Create a recovery deployment configuration based on
deployment/deployment.yml.

Update the recovery configuration to:

- Use a distinct deployment name, such as green.
- Reference telecom-churn-model version 1.
- Set DEPLOYED_MODEL_VERSION to 1.
- Preserve the compatible scoring environment.
- Preserve the validated scoring implementation.

Do not overwrite the existing blue deployment.

Create the recovery deployment without assigning
production traffic.

    az ml online-deployment create --file deployment/rollback_deployment.yml --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction

The rollback_deployment.yml file must be prepared
and reviewed before executing this command.

## 6. Validate the Recovery Deployment

Invoke the recovery deployment directly:

    az ml online-endpoint invoke --name telecom-churn-endpoint-268319h --deployment-name green --request-file deployment/sample_request.json --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction

Verify:

- Successful authenticated inference.
- Correct model version.
- Valid prediction response.
- Valid probability ranges.
- Expected risk classification.
- Input validation and error handling.
- Compatibility with the application backend.

The current integrated inference client expects
model version 2.

The expected model version must therefore be updated
and tested before routing application traffic to
model version 1.

Any frontend model version labels must also be updated.

## 7. Traffic Reallocation

Only after successful verification and authorization,
redirect endpoint traffic to the recovery deployment.

    az ml online-endpoint update --name telecom-churn-endpoint-268319h --traffic "green=100 blue=0" --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction

Verify endpoint traffic allocation and repeat
authenticated inference and integrated application tests.

## 8. Recovery Reversal

If the recovery deployment fails validation, retain
or restore traffic to the original blue deployment.

    az ml online-endpoint update --name telecom-churn-endpoint-268319h --traffic "blue=100 green=0" --resource-group rg-applied-ai-deployment --workspace-name mlw-discharge-prediction

Restore the application model version expectation
to version 2 if it was changed.

## 9. Foundation Model Failure Recovery

Foundation model failures are handled independently
of machine learning deployment rollback.

If Gemini generation fails or produces invalid output,
the integrated service returns validated rule-based
retention recommendations.

Azure ML predictions remain available when the
foundation model component alone fails.

This recovery mechanism has been verified through
automated tests and a controlled Streamlit failure
simulation.

## 10. Verification Status

| Recovery control | Status |
|---|---|
| Model versioning | Implemented and verified |
| Previous model retained | Verified |
| Active deployment verification | Completed |
| Quality gate rejection | Tested |
| Foundation model fallback | Tested |
| Blue-green rollback procedure | Documented |
| Live model rollback | Not executed |

## 11. Cost and Operational Considerations

Maintaining multiple Azure ML online deployments
may increase compute costs.

A recovery deployment should only be provisioned
when required and after reviewing available cloud
resources and budget.

## 12. Conclusion

The proposed rollback strategy preserves the active
deployment while a previously approved model is
independently validated.

The procedure is designed to reduce operational risk
and prevent unverified models from receiving traffic.

A live rollback was not performed during the academic
prototype demonstration. The documented commands
require appropriate preparation, compatibility
verification and authorization before execution.
