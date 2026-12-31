
# IBM Telco Customer Churn Dataset

## Dataset Overview

The IBM Telco Customer Churn dataset is used to develop
a binary classification model for predicting customer churn.

## Dataset Characteristics

- Total records: 7,043
- Total columns: 21
- Target variable: Churn
- Retained customers: 5,174
- Churned customers: 1,869
- Churn rate: 26.54%

## Data Quality Assessment

- Duplicate records: 0
- Duplicate customer IDs: 0
- Missing or invalid TotalCharges values: 11
- Initial data validation: Passed

## Preprocessing Strategy

- Convert TotalCharges to a numeric data type.
- Handle missing or invalid values.
- Exclude customerID from model training.
- Encode categorical variables.
- Encode the binary target variable.
- Apply stratified training and testing splits.
- Prevent data leakage during preprocessing.

## Dataset Setup

Download the IBM Telco Customer Churn dataset from
its original distribution source.

Rename the downloaded CSV file to telco_churn.csv
and place it inside the data directory.

The raw dataset is excluded from version control
because redistribution permissions have not been verified.

## Validation

Run the following command from the project root:

    python src/validate_data.py
