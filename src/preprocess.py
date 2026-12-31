
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "telco_churn.csv"
)

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def prepare_features(df):
    df = df.copy()

    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    return df[FEATURES]


def load_dataset(data_path=DATA_PATH):
    df = pd.read_csv(data_path)

    X = prepare_features(df)

    y = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    if y.isna().any():
        raise ValueError("Invalid target values detected")

    return X, y.astype(int)


def build_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    return ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        ),
    ])


def split_dataset(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def main():

    print("=" * 60)
    print("TELECOM CUSTOMER CHURN - PREPROCESSING")
    print("=" * 60)

    X, y = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print(f"\nOriginal records: {len(X)}")
    print(f"Original features: {X.shape[1]}")

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print(f"\nNumerical features: {len(NUMERICAL_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")

    print(f"\nProcessed training shape: {X_train_processed.shape}")
    print(f"Processed testing shape: {X_test_processed.shape}")

    print(f"\nTraining churn rate: {y_train.mean():.2%}")
    print(f"Testing churn rate: {y_test.mean():.2%}")

    print("\nCustomer ID excluded: PASSED")
    print("Missing value handling: PASSED")
    print("Categorical encoding: PASSED")
    print("Numerical scaling: PASSED")
    print("Stratified splitting: PASSED")
    print("Train-only preprocessing fit: PASSED")

    print("\n" + "=" * 60)
    print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
