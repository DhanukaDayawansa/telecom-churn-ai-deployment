
import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from datetime import datetime, timezone


REQUIRED_METRICS = (
    "accuracy",
    "roc_auc",
    "precision",
    "recall",
    "f1",
)

REQUIRED_ARTIFACTS = (
    "model.joblib",
    "metrics.json",
    "environment.json",
    "model_comparison.csv",
)


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def valid_metric(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def evaluate_quality(artifacts_path, policy_path, output_path):

    artifacts_path = Path(artifacts_path)
    policy_path = Path(policy_path)
    output_path = Path(output_path)

    output_path.mkdir(parents=True, exist_ok=True)

    approved_path = output_path / "approved_model"

    if approved_path.exists():
        shutil.rmtree(approved_path)

    results = {}
    failures = []
    policy_version = "unknown"
    model_name = "unknown"

    print("=" * 65)
    print("AUTOMATED MODEL QUALITY GATE")
    print("=" * 65)

    try:
        policy = load_json(policy_path)
        metrics = load_json(artifacts_path / "metrics.json")

        policy_version = policy["policy_version"]
        model_name = metrics.get("model_name", "unknown")

        thresholds = policy["minimum_metrics"]

        if set(thresholds) != set(REQUIRED_METRICS):
            raise ValueError("Invalid policy metric definitions")

        for flag in (
            "require_all_metrics",
            "reject_missing_metrics",
            "reject_invalid_metrics",
        ):
            if policy.get(flag) is not True:
                raise ValueError(f"Invalid policy setting: {flag}")

        for metric_name in REQUIRED_METRICS:

            minimum = thresholds[metric_name]
            actual = metrics.get(metric_name)

            if not valid_metric(minimum):
                raise ValueError(
                    f"Invalid threshold: {metric_name}"
                )

            if not valid_metric(actual):
                results[metric_name] = {
                    "actual": None,
                    "minimum": minimum,
                    "status": "FAILED",
                }

                failures.append(
                    f"{metric_name}: missing or invalid value"
                )

                print(f"{metric_name}: FAILED - invalid value")
                continue

            passed = actual >= minimum

            results[metric_name] = {
                "actual": actual,
                "minimum": minimum,
                "status": "PASSED" if passed else "FAILED",
            }

            status = "PASSED" if passed else "FAILED"

            print(
                f"{metric_name:12} | "
                f"Actual: {actual:.4f} | "
                f"Minimum: {minimum:.4f} | "
                f"{status}"
            )

            if not passed:
                failures.append(
                    f"{metric_name}: {actual:.4f} "
                    f"below threshold {minimum:.4f}"
                )

        for filename in REQUIRED_ARTIFACTS:

            artifact = artifacts_path / filename

            if not artifact.is_file():
                failures.append(f"Missing artifact: {filename}")

            elif artifact.stat().st_size == 0:
                failures.append(f"Empty artifact: {filename}")

        if not failures:

            approved_path.mkdir(parents=True, exist_ok=True)

            for filename in REQUIRED_ARTIFACTS:
                shutil.copy2(
                    artifacts_path / filename,
                    approved_path / filename,
                )

    except Exception as error:
        failures.append(f"Quality gate error: {error}")

    passed = not failures

    if not passed and approved_path.exists():
        shutil.rmtree(approved_path)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy_version": policy_version,
        "model_name": model_name,
        "overall_status": "PASSED" if passed else "FAILED",
        "approved_for_registration": passed,
        "metrics": results,
        "failures": failures,
    }

    report_path = output_path / "quality_gate_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("=" * 65)
    print(f"QUALITY GATE RESULT: {report['overall_status']}")
    print(f"Approved for registration: {passed}")
    print(f"Report saved to: {report_path}")

    if passed:
        print("MODEL ACCEPTED")
        print(f"Approved artifacts: {approved_path}")
    else:
        print("MODEL REJECTED")

        for failure in failures:
            print(f" - {failure}")

    print("=" * 65)

    return passed


def main():

    parser = argparse.ArgumentParser(
        description="Automated model quality gate"
    )

    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    passed = evaluate_quality(
        args.artifacts,
        args.policy,
        args.output,
    )

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
