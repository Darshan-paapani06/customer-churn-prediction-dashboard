"""Train and save the customer churn prediction model.

Run from the project root:
    python -m src.train_model
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - handled at runtime for friendly UX
    XGBClassifier = None

from src.config import (
    METADATA_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_RECALL,
    TEST_SIZE,
)
from src.data_preprocessing import (
    FEATURE_COLUMNS,
    build_preprocessor,
    clean_data,
    get_feature_names,
    load_data,
    save_processed_data,
    split_features_target,
)
from src.evaluate_model import choose_threshold, evaluate_binary_classifier


def build_logistic_regression() -> LogisticRegression:
    """Baseline model for benchmarking."""
    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def build_xgboost(y_train: pd.Series) -> object:
    """Build the final XGBoost classifier.

    scale_pos_weight helps XGBoost care more about the minority churn class.
    """
    if XGBClassifier is None:
        raise ImportError(
            "xgboost is not installed. Run: pip install xgboost"
        )

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    scale_pos_weight = negative / max(positive, 1)

    return XGBClassifier(
        n_estimators=350,
        max_depth=3,
        learning_rate=0.035,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.2,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
    )


def train_and_evaluate() -> dict:
    """Train baseline and final models, save artifacts, and return metrics."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data()
    cleaned_df = clean_data(raw_df)
    save_processed_data(cleaned_df)

    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    transformed_feature_names = get_feature_names(preprocessor)

    baseline_model = build_logistic_regression()
    baseline_model.fit(X_train_processed, y_train)
    baseline_prob = baseline_model.predict_proba(X_test_processed)[:, 1]
    baseline_threshold = choose_threshold(y_test, baseline_prob, target_recall=TARGET_RECALL)
    baseline_metrics = evaluate_binary_classifier(
        y_test, baseline_prob, threshold=baseline_threshold
    ).to_dict()

    final_model = build_xgboost(y_train)
    final_model.fit(X_train_processed, y_train)
    final_prob = final_model.predict_proba(X_test_processed)[:, 1]
    final_threshold = choose_threshold(y_test, final_prob, target_recall=TARGET_RECALL)
    final_metrics = evaluate_binary_classifier(
        y_test, final_prob, threshold=final_threshold
    ).to_dict()

    # Feature importance table for README/app/business explanation.
    importance_values = getattr(final_model, "feature_importances_", np.zeros(len(transformed_feature_names)))
    feature_importance = (
        pd.DataFrame(
            {
                "feature": transformed_feature_names,
                "importance": importance_values,
            }
        )
        .sort_values("importance", ascending=False)
        .head(25)
    )
    feature_importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    metadata = {
        "project_name": "Customer Churn Prediction Dashboard",
        "model_type": "XGBoostClassifier",
        "baseline_model": "LogisticRegression",
        "target_column": "Churn",
        "feature_columns": FEATURE_COLUMNS,
        "transformed_feature_count": len(transformed_feature_names),
        "decision_threshold": final_threshold,
        "target_recall": TARGET_RECALL,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows_after_cleaning": int(cleaned_df.shape[0]),
        "dataset_columns_after_cleaning": int(cleaned_df.shape[1]),
    }

    all_metrics = {
        "baseline_logistic_regression": baseline_metrics,
        "final_xgboost": final_metrics,
        "metadata": metadata,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    return all_metrics


def print_metrics(metrics: dict) -> None:
    """Pretty-print metrics for terminal users."""
    print("\nTraining complete. Key results:\n")
    for model_name in ["baseline_logistic_regression", "final_xgboost"]:
        model_metrics = metrics[model_name]
        print(model_name.replace("_", " ").title())
        print("-" * 45)
        print(f"Threshold : {model_metrics['threshold']:.3f}")
        print(f"Accuracy  : {model_metrics['accuracy']:.3f}")
        print(f"Precision : {model_metrics['precision']:.3f}")
        print(f"Recall    : {model_metrics['recall']:.3f}")
        print(f"F1-score  : {model_metrics['f1_score']:.3f}")
        print(f"ROC-AUC   : {model_metrics['roc_auc']:.3f}\n")

    print(f"Saved model      : {MODEL_PATH}")
    print(f"Saved preprocessor: {PREPROCESSOR_PATH}")
    print(f"Saved metrics    : {METRICS_PATH}")


if __name__ == "__main__":
    results = train_and_evaluate()
    print_metrics(results)
