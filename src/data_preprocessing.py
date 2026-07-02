"""Data loading, validation, cleaning, and preprocessing utilities.

The IBM Telco Customer Churn dataset contains customer demographics,
subscription details, billing information, and a churn label. This module keeps
all data preparation logic in one place so the notebook, training script, tests,
and Streamlit app can reuse the same business rules.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATASET_URL,
    ID_COLUMN,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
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
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def download_dataset(url: str = DATASET_URL, output_path: Path = RAW_DATA_PATH) -> Path:
    """Download the raw CSV dataset if it is not already available.

    Parameters
    ----------
    url:
        Public raw CSV URL.
    output_path:
        Local destination path.

    Returns
    -------
    pathlib.Path
        Path to the downloaded or existing CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    return output_path


def load_data(path: Path | str = RAW_DATA_PATH, download_if_missing: bool = True) -> pd.DataFrame:
    """Load the churn CSV into a DataFrame."""
    csv_path = Path(path)
    if not csv_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Dataset not found: {csv_path}")
        csv_path = download_dataset(output_path=csv_path)

    df = pd.read_csv(csv_path)
    validate_columns(df.columns)
    return df


def validate_columns(columns: Iterable[str]) -> None:
    """Raise a helpful error if the dataset schema is not the expected one."""
    missing = sorted(set(EXPECTED_COLUMNS) - set(columns))
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw customer churn data.

    Key cleaning rules:
    - Convert TotalCharges to numeric. The original CSV stores it as text and
      contains blank strings for a few new customers.
    - Remove rows where TotalCharges cannot be recovered.
    - Convert target labels from Yes/No to 1/0.
    - Drop duplicate customer IDs.
    """
    cleaned = df.copy()

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned = cleaned.dropna(subset=["TotalCharges"])
    cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN])

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    if cleaned[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains labels other than Yes/No.")
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)
    return cleaned


def save_processed_data(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> Path:
    """Save cleaned data for reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return model features and target label."""
    missing = sorted(set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns))
    if missing:
        raise ValueError("Missing columns before split: " + ", ".join(missing))

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create the preprocessing pipeline.

    Numeric features are median-imputed and scaled. Categorical features are
    most-frequent-imputed and one-hot encoded. Unknown categories are ignored so
    the deployed dashboard does not break when a future customer has a new value.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Get transformed feature names after fitting the preprocessor."""
    feature_names: list[str] = []

    numeric_names = list(NUMERIC_FEATURES)
    feature_names.extend(numeric_names)

    cat_pipeline = preprocessor.named_transformers_["cat"]
    onehot = cat_pipeline.named_steps["onehot"]
    cat_names = onehot.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    feature_names.extend(cat_names)

    return feature_names


def make_customer_dataframe(customer_data: dict) -> pd.DataFrame:
    """Create a one-row DataFrame for app-based single-customer prediction."""
    row = {column: customer_data.get(column, np.nan) for column in FEATURE_COLUMNS}
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def prepare_dataset() -> pd.DataFrame:
    """End-to-end raw to processed data preparation."""
    raw_df = load_data()
    processed_df = clean_data(raw_df)
    save_processed_data(processed_df)
    return processed_df


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Processed dataset saved to {PROCESSED_DATA_PATH}")
    print(f"Rows: {dataset.shape[0]:,} | Columns: {dataset.shape[1]:,}")
