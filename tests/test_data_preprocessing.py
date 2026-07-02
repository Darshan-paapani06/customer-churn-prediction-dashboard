import pandas as pd
import pytest

from src.data_preprocessing import (
    EXPECTED_COLUMNS,
    clean_data,
    make_customer_dataframe,
    validate_columns,
)


def sample_raw_dataframe():
    return pd.DataFrame(
        {
            "customerID": ["0001", "0002", "0002"],
            "gender": ["Female", "Male", "Male"],
            "SeniorCitizen": [0, 1, 1],
            "Partner": ["Yes", "No", "No"],
            "Dependents": ["No", "No", "No"],
            "tenure": [1, 10, 10],
            "PhoneService": ["No", "Yes", "Yes"],
            "MultipleLines": ["No phone service", "No", "No"],
            "InternetService": ["DSL", "Fiber optic", "Fiber optic"],
            "OnlineSecurity": ["No", "No", "No"],
            "OnlineBackup": ["Yes", "No", "No"],
            "DeviceProtection": ["No", "No", "No"],
            "TechSupport": ["No", "No", "No"],
            "StreamingTV": ["No", "Yes", "Yes"],
            "StreamingMovies": ["No", "Yes", "Yes"],
            "Contract": ["Month-to-month", "One year", "One year"],
            "PaperlessBilling": ["Yes", "No", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Mailed check"],
            "MonthlyCharges": [29.85, 56.95, 56.95],
            "TotalCharges": ["29.85", " ", "569.50"],
            "Churn": ["No", "Yes", "Yes"],
        }
    )


def test_validate_columns_accepts_expected_schema():
    validate_columns(EXPECTED_COLUMNS)


def test_validate_columns_raises_for_missing_column():
    columns = [column for column in EXPECTED_COLUMNS if column != "Churn"]
    with pytest.raises(ValueError, match="Churn"):
        validate_columns(columns)


def test_clean_data_converts_total_charges_and_target():
    cleaned = clean_data(sample_raw_dataframe())
    assert cleaned["TotalCharges"].dtype.kind in "fi"
    assert set(cleaned["Churn"].unique()) <= {0, 1}
    assert cleaned["customerID"].is_unique
    assert cleaned.shape[0] == 2


def test_make_customer_dataframe_contains_expected_features():
    customer = {
        "tenure": 12,
        "MonthlyCharges": 80.5,
        "TotalCharges": 900.0,
        "SeniorCitizen": 0,
        "gender": "Female",
    }
    df = make_customer_dataframe(customer)
    assert df.shape[0] == 1
    assert "tenure" in df.columns
    assert df.loc[0, "MonthlyCharges"] == 80.5
