"""Train Linear Regression and Random Forest Regression models on preprocessed insurance data."""

import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region_northeast",
    "region_northwest",
    "region_southeast",
    "region_southwest",
]
TARGET_COLUMN = "charges"


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute regression evaluation metrics."""
    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4)}


def train_and_save(data_path: str, models_dir: str = "models") -> dict:
    """Load preprocessed CSV, train Linear & Random Forest models, and save artifacts."""
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_metrics = evaluate_model(lr_model, X_test, y_test)

    rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_metrics = evaluate_model(rf_model, X_test, y_test)

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(lr_model, os.path.join(models_dir, "linear_regression.pkl"))
    joblib.dump(rf_model, os.path.join(models_dir, "random_forest.pkl"))

    metrics = {
        "features": FEATURE_COLUMNS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "linear_regression": {
            **lr_metrics,
            "intercept": round(float(lr_model.intercept_), 2),
            "coefficients": {
                col: round(float(coef), 4)
                for col, coef in zip(FEATURE_COLUMNS, lr_model.coef_)
            },
        },
        "random_forest": {
            **rf_metrics,
            "feature_importances": {
                col: round(float(imp), 4)
                for col, imp in zip(FEATURE_COLUMNS, rf_model.feature_importances_)
            },
        },
    }

    with open(os.path.join(models_dir, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train healthcare cost models.")
    parser.add_argument(
        "--data",
        default="data/insurance_preprocessed.csv",
        help="Path to preprocessed CSV dataset.",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory to save trained models and metrics.",
    )
    args = parser.parse_args()
    results = train_and_save(args.data, args.models_dir)
    print(json.dumps(results, indent=2))
