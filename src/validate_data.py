
from pathlib import Path
import pandas as pd

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "telco_churn.csv"
)


def validate_data():
    print("=" * 60)
    print("TELECOM CUSTOMER CHURN - DATA VALIDATION")
    print("=" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print(f"\nTotal records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    required_columns = {
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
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

    duplicate_rows = df.duplicated().sum()
    duplicate_ids = df["customerID"].duplicated().sum()

    print(f"\nDuplicate rows: {duplicate_rows}")
    print(f"Duplicate customer IDs: {duplicate_ids}")

    total_charges = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    invalid_charges = total_charges.isna().sum()

    print(f"\nMissing or invalid TotalCharges: {invalid_charges}")

    print("\nTarget distribution:")
    print(df["Churn"].value_counts())

    churn_rate = (df["Churn"] == "Yes").mean() * 100
    print(f"\nCustomer churn rate: {churn_rate:.2f}%")

    if set(df["Churn"].unique()) != {"Yes", "No"}:
        raise ValueError("Invalid target labels")

    if duplicate_rows > 0 or duplicate_ids > 0:
        raise ValueError("Duplicate records detected")

    if df.drop(columns=["TotalCharges"]).isna().any().any():
        raise ValueError("Unexpected missing values detected")

    print("\n" + "=" * 60)
    print("INITIAL DATA VALIDATION PASSED")
    print("TotalCharges issues require preprocessing.")
    print("=" * 60)


if __name__ == "__main__":
    validate_data()
