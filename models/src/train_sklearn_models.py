#!/usr/bin/env python3
import json
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    XGBRegressor = None  # type: ignore


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["price"])
    df["mileage_numeric"] = pd.to_numeric(df["mileage"], errors="coerce")
    df["mileage_numeric"] = df["mileage_numeric"].fillna(-1)
    df["year"] = df["year"].fillna(-1)
    df["saleDate"] = pd.to_datetime(df["saleDate"], errors="coerce")
    df["saleMonth"] = df["saleDate"].dt.month.fillna(0).astype(int)
    df["saleDayOfWeek"] = df["saleDate"].dt.dayofweek.fillna(0).astype(int)
    df["state"] = (
        df["location"]
        .str.split(",")
        .str[-1]
        .str.strip()
        .str.split()
        .str[0]
        .fillna("Unknown")
    )
    df["transmission"] = df["transmission"].fillna("Unknown")
    df["noReserve"] = df["noReserve"].astype(int)
    df["sellerType"] = (df["sellerType"].fillna("private") == "dealer").astype(int)
    df["makeModel"] = df["makeModel"].fillna("Unknown")
    return df


def encode_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    encoders: dict = {}
    for col in ["transmission", "state"]:
        le = LabelEncoder()
        train_df[f"{col}_encoded"] = le.fit_transform(train_df[col])
        test_df[f"{col}_encoded"] = test_df[col].apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )
        encoders[col] = le

    makeModel_means = train_df.groupby("makeModel")["price"].mean().reset_index()
    makeModel_means.columns = ["makeModel", "makeModel_encoded"]
    train_mean = float(train_df["price"].mean())

    train_df = train_df.merge(makeModel_means, on="makeModel", how="left")
    train_df["makeModel_encoded"] = train_df["makeModel_encoded"].fillna(train_mean)

    test_df = test_df.merge(makeModel_means, on="makeModel", how="left")
    test_df["makeModel_encoded"] = test_df["makeModel_encoded"].fillna(train_mean)

    encoders["makeModel"] = makeModel_means
    return train_df, test_df, encoders


def get_features(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        df[
            [
                "makeModel_encoded",
                "year",
                "mileage_numeric",
                "transmission_encoded",
                "bidCount",
                "commentCount",
                "noReserve",
                "sellerType",
                "state_encoded",
                "saleMonth",
                "saleDayOfWeek",
            ]
        ].values
    )


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validate: np.ndarray,
    y_validate: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict, str]:
    models: dict = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=25,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",  # type: ignore
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
        ),
    }
    if XGBOOST_AVAILABLE and XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )

    results: dict = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        validate_pred = model.predict(X_validate)
        test_pred = model.predict(X_test)
        results[name] = {
            "model": model,
            "train_mae": mean_absolute_error(y_train, train_pred),
            "validate_mae": mean_absolute_error(y_validate, validate_pred),
            "test_mae": mean_absolute_error(y_test, test_pred),
            "train_rmse": np.sqrt(mean_squared_error(y_train, train_pred)),
            "validate_rmse": np.sqrt(mean_squared_error(y_validate, validate_pred)),
            "test_rmse": np.sqrt(mean_squared_error(y_test, test_pred)),
            "train_r2": r2_score(y_train, train_pred),
            "validate_r2": r2_score(y_validate, validate_pred),
            "test_r2": r2_score(y_test, test_pred),
            "validate_pred": validate_pred,
            "test_pred": test_pred,
        }

    # Select best model by validation R2
    best_model_name: str = max(results, key=lambda k: results[k]["validate_r2"])
    return results, best_model_name


def plot_results(results, y_test, best_model_name, feature_cols):
    plt.figure(figsize=(20, 12))
    model_names = list(results.keys())
    test_maes = [results[m]["test_mae"] for m in model_names]
    test_r2s = [results[m]["test_r2"] for m in model_names]
    best_pred = results[best_model_name]["test_pred"]
    residuals = y_test - best_pred

    plt.subplot(2, 3, 1)
    bars = plt.bar(model_names, test_maes)
    bars[model_names.index(best_model_name)].set_color("green")
    plt.ylabel("Test MAE ($)")
    plt.title("Model Comparison - MAE")
    plt.xticks(rotation=45)

    plt.subplot(2, 3, 2)
    bars = plt.bar(model_names, test_r2s)
    bars[model_names.index(best_model_name)].set_color("green")
    plt.ylabel("Test R² Score")
    plt.title("Model Comparison - R² Score")
    plt.xticks(rotation=45)

    plt.subplot(2, 3, 3)
    plt.scatter(y_test, best_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    plt.xlabel("Actual Price ($)")
    plt.ylabel("Predicted Price ($)")
    plt.title(f"{best_model_name} - Predictions vs Actual")
    plt.grid(True)

    plt.subplot(2, 3, 4)
    plt.scatter(best_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color="r", linestyle="--", lw=2)
    plt.xlabel("Predicted Price ($)")
    plt.ylabel("Residuals ($)")
    plt.title(f"{best_model_name} - Residual Plot")
    plt.grid(True)

    plt.subplot(2, 3, 5)
    plt.hist(residuals, bins=50, edgecolor="black")
    plt.axvline(x=0, color="r", linestyle="--", lw=2)
    plt.xlabel("Residuals ($)")
    plt.ylabel("Frequency")
    plt.title("Distribution of Prediction Errors")
    plt.grid(True)

    plt.subplot(2, 3, 6)
    best_model = results[best_model_name]["model"]
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])
        plt.xlabel("Importance")
        plt.title("Feature Importances")
        plt.gca().invert_yaxis()
    else:
        plt.text(
            0.5,
            0.5,
            "Feature importance\nnot available",
            ha="center",
            va="center",
            fontsize=12,
        )
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("models/sklearn_model_performance.png", dpi=300, bbox_inches="tight")


def main() -> None:
    # Load splits
    train_df = pd.read_parquet("data/train.parquet")
    validate_df = pd.read_parquet("data/validate.parquet")
    test_df = pd.read_parquet("data/test.parquet")

    # Preprocess
    train_df = preprocess_data(train_df)
    validate_df = preprocess_data(validate_df)
    test_df = preprocess_data(test_df)

    # Save a copy of the original train_df for encoding other splits
    train_df_for_encoding = train_df.copy()

    # Encode features (fit on train, transform on validate and test)
    train_df, validate_df, encoders = encode_features(train_df, validate_df)
    _, test_df, _ = encode_features(
        train_df_for_encoding, test_df
    )  # Use original train for test

    feature_cols = [
        "makeModel_encoded",
        "year",
        "mileage_numeric",
        "transmission_encoded",
        "bidCount",
        "commentCount",
        "noReserve",
        "sellerType",
        "state_encoded",
        "saleMonth",
        "saleDayOfWeek",
    ]

    X_train = get_features(train_df)
    y_train = np.asarray(train_df["price"].values)
    X_validate = get_features(validate_df)
    y_validate = np.asarray(validate_df["price"].values)
    X_test = get_features(test_df)
    y_test = np.asarray(test_df["price"].values)

    results, best_model_name = train_models(
        X_train, y_train, X_validate, y_validate, X_test, y_test
    )
    plot_results(results, y_test, best_model_name, feature_cols)

    best_model = results[best_model_name]["model"]
    joblib.dump(best_model, "models/sklearn_model.pkl")
    joblib.dump(encoders, "models/sklearn_encoders.pkl")

    config = {
        "model_type": best_model_name,
        "feature_cols": feature_cols,
        "validate_mae": float(results[best_model_name]["validate_mae"]),
        "validate_rmse": float(results[best_model_name]["validate_rmse"]),
        "validate_r2": float(results[best_model_name]["validate_r2"]),
        "test_mae": float(results[best_model_name]["test_mae"]),
        "test_rmse": float(results[best_model_name]["test_rmse"]),
        "test_r2": float(results[best_model_name]["test_r2"]),
        "trained_at": datetime.now().isoformat(),
    }
    with open("models/sklearn_model_config.json", "w") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
