
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from preprocess import FEATURES

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "telco_churn.csv"
)


def validate_data(data_path=DATA_PATH, output_dir=None):

    data_path = Path(data_path)

    print("=" * 60)
    print("TELECOM CUSTOMER CHURN - DATA VALIDATION")
    print("=" * 60)

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if df.empty:
        raise ValueError("Dataset is empty")

    print(f"\nTotal records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    required_columns = set(FEATURES) | {
        "customerID",
        "Churn"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    print("\nRequired columns: PASSED")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["customerID"].duplicated().sum())

    print(f"\nDuplicate rows: {duplicate_rows}")
    print(f"Duplicate customer IDs: {duplicate_ids}")

    total_charges = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    invalid_charges = int(total_charges.isna().sum())

    print(f"\nMissing or invalid TotalCharges: {invalid_charges}")

    print("\nTarget distribution:")
    print(df["Churn"].value_counts())

    churn_rate = float((df["Churn"] == "Yes").mean())

    print(f"\nCustomer churn rate: {churn_rate:.2%}")

    if set(df["Churn"].unique()) != {"Yes", "No"}:
        raise ValueError("Invalid target labels")

    if duplicate_rows > 0 or duplicate_ids > 0:
        raise ValueError("Duplicate records detected")

    if df.drop(columns=["TotalCharges"]).isna().any().any():
        raise ValueError("Unexpected missing values detected")

    report = {
        "status": "PASSED",
        "total_records": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": duplicate_rows,
        "duplicate_customer_ids": duplicate_ids,
        "invalid_total_charges": invalid_charges,
        "churn_rate": churn_rate,
        "churn_yes": int((df["Churn"] == "Yes").sum()),
        "churn_no": int((df["Churn"] == "No").sum())
    }

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        validated_file = output_dir / "validated_data.csv"

        shutil.copyfile(data_path, validated_file)

        with open(
            output_dir / "validation_report.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(report, file, indent=4)

        print(f"\nValidated dataset: {validated_file}")
        print(f"Validation report: {output_dir / 'validation_report.json'}")

    print("\n" + "=" * 60)
    print("DATA VALIDATION PASSED")
    print("TotalCharges issues will be handled during preprocessing.")
    print("=" * 60)

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Validate telecom customer churn dataset"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    validate_data(
        data_path=args.data,
        output_dir=args.output
    )
