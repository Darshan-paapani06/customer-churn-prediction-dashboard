"""Prediction utilities used by Streamlit and batch scoring scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Literal

import joblib
import numpy as np
import pandas as pd

from src.config import METADATA_PATH, MODEL_PATH, PREDICTIONS_PATH, PREPROCESSOR_PATH
from src.data_preprocessing import FEATURE_COLUMNS, make_customer_dataframe

RiskLabel = Literal["Low Risk", "Medium Risk", "High Risk"]


def load_artifacts(
    model_path: Path = MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    metadata_path: Path = METADATA_PATH,
):
    """Load trained model, preprocessor, and metadata."""
    missing = [
        str(path)
        for path in [model_path, preprocessor_path, metadata_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts. Train the model first with: "
            "python -m src.train_model\nMissing files: " + ", ".join(missing)
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, preprocessor, metadata


def risk_bucket(probability: float) -> RiskLabel:
    """Convert churn probability into a stakeholder-friendly risk segment."""
    if probability >= 0.70:
        return "High Risk"
    if probability >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def business_recommendation(probability: float) -> str:
    """Return a simple business action based on churn probability."""
    label = risk_bucket(probability)
    if label == "High Risk":
        return (
            "Immediate retention action recommended: assign a customer success "
            "agent, offer a personalized discount, and review service issues."
        )
    if label == "Medium Risk":
        return (
            "Monitor closely: send engagement offers, review plan fit, and check "
            "support satisfaction signals."
        )
    return (
        "Customer appears stable: continue regular engagement and loyalty communication."
    )


def predict_proba(input_df: pd.DataFrame) -> np.ndarray:
    """Predict churn probability for one or more customers."""
    model, preprocessor, _metadata = load_artifacts()
    missing_features = sorted(set(FEATURE_COLUMNS) - set(input_df.columns))
    if missing_features:
        raise ValueError("Input data is missing features: " + ", ".join(missing_features))

    transformed = preprocessor.transform(input_df[FEATURE_COLUMNS])
    probabilities = model.predict_proba(transformed)[:, 1]
    return probabilities


def predict_single_customer(customer_data: Dict) -> Dict[str, object]:
    """Predict churn for one customer represented as a dictionary."""
    _model, _preprocessor, metadata = load_artifacts()
    threshold = float(metadata.get("decision_threshold", 0.50))

    input_df = make_customer_dataframe(customer_data)
    probability = float(predict_proba(input_df)[0])
    prediction = int(probability >= threshold)

    return {
        "churn_probability": probability,
        "churn_prediction": prediction,
        "risk_label": risk_bucket(probability),
        "decision_threshold": threshold,
        "recommendation": business_recommendation(probability),
    }


def score_batch(input_df: pd.DataFrame) -> pd.DataFrame:
    """Score a batch of customers and return a report DataFrame."""
    _model, _preprocessor, metadata = load_artifacts()
    threshold = float(metadata.get("decision_threshold", 0.50))

    scored = input_df.copy()
    probabilities = predict_proba(scored)
    scored["churn_probability"] = probabilities
    scored["predicted_churn"] = (probabilities >= threshold).astype(int)
    scored["risk_label"] = [risk_bucket(float(prob)) for prob in probabilities]
    scored["recommended_action"] = [
        business_recommendation(float(prob)) for prob in probabilities
    ]
    return scored


def save_batch_predictions(scored_df: pd.DataFrame, path: Path = PREDICTIONS_PATH) -> Path:
    """Save batch-scored predictions to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    example_customer = {
        "SeniorCitizen": 0,
        "tenure": 6,
        "MonthlyCharges": 79.85,
        "TotalCharges": 480.30,
        "gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }
    print(predict_single_customer(example_customer))
