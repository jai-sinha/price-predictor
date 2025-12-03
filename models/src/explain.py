#!/usr/bin/env python3
"""
LLM-powered price explanation with similar listing retrieval.
Uses OpenRouter for LLM access (compatible with OpenAI SDK).
"""

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import euclidean_distances


# Initialize OpenRouter client
def get_llm_client():
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable not set")

    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )


def preprocess_input(data, encoders):
    """Preprocess a single input for prediction."""
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()

    # Handle mileage
    df["mileage_numeric"] = pd.to_numeric(df["mileage"], errors="coerce")
    df["has_mileage"] = (~df["mileage_numeric"].isna()).astype(int)
    df["mileage_numeric"] = df["mileage_numeric"].fillna(0)

    # Fill missing year
    if "year" not in df.columns:
        df["year"] = 2020
    else:
        if df["year"].isna().any():
            df["year"] = df["year"].fillna(2020)

    # Handle dates
    if "saleDate" in df.columns:
        df["saleDate"] = pd.to_datetime(df["saleDate"], errors="coerce")
        df["saleMonth"] = df["saleDate"].dt.month.fillna(0).astype(int)
        df["saleDayOfWeek"] = df["saleDate"].dt.dayofweek.fillna(0).astype(int)
    else:
        df["saleMonth"] = 0
        df["saleDayOfWeek"] = 0

    # Parse location to get state
    if "location" in df.columns:
        df["state"] = (
            df["location"].str.split(",").str[-1].str.strip().str.split().str[0]
        )
    else:
        df["state"] = "Unknown"
    df["state"] = df["state"].fillna("Unknown")

    # Handle transmission
    if "transmission" not in df.columns:
        df["transmission"] = "Unknown"
    df["transmission"] = df["transmission"].fillna("Unknown")

    # Convert boolean noReserve to int
    if "noReserve" not in df.columns:
        df["noReserve"] = False
    df["noReserve"] = df["noReserve"].astype(int)

    # Handle sellerType
    if "sellerType" not in df.columns:
        df["sellerType"] = "private"
    df["sellerType"] = df["sellerType"].fillna("private")
    df["sellerType"] = (df["sellerType"] == "dealer").astype(int)

    # Handle makeModel
    if "makeModel" not in df.columns:
        df["makeModel"] = "Unknown"
    df["makeModel"] = df["makeModel"].fillna("Unknown")

    # Default values
    if "commentCount" not in df.columns:
        df["commentCount"] = 0
    if "bidCount" not in df.columns:
        df["bidCount"] = 0

    return df


def prepare_features_for_prediction(df, encoders):
    """Prepare and encode all features needed for the model."""
    df = df.copy()

    # Parse location to get state (if location exists but state doesn't)
    if "location" in df.columns and "state" not in df.columns:
        df["state"] = (
            df["location"].str.split(",").str[-1].str.strip().str.split().str[0]
        )
        df["state"] = df["state"].fillna("Unknown")
    elif "state" not in df.columns:
        df["state"] = "Unknown"

    # Ensure all numeric features are present and filled
    for col in [
        "year",
        "mileage_numeric",
        "has_mileage",
        "bidCount",
        "commentCount",
        "noReserve",
        "sellerType",
    ]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.Series(pd.to_numeric(df[col], errors="coerce")).fillna(0)

    # Ensure date features exist
    for col in ["saleMonth", "saleDayOfWeek"]:
        if col not in df.columns:
            df[col] = 0

    # Encode categorical features
    for col, encoder in encoders.items():
        if col == "makeModel":
            # Target-encoded makeModel (maps to mean price)
            makeModel_means = encoder
            df[f"{col}_encoded"] = df[col].map(makeModel_means)
            df[f"{col}_encoded"] = df[f"{col}_encoded"].fillna(
                df["price"].mean() if "price" in df else 0
            )
        else:
            # Label-encoded features (transmission, state)
            if col in df.columns:
                df[f"{col}_encoded"] = df[col].apply(
                    lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
                )

    return df


def find_similar_listings(input_features, train_df, encoders, feature_cols, k=5):
    """Find K most similar listings from training set using euclidean distance."""
    # Prepare train data with same encoding as input
    train_processed = prepare_features_for_prediction(train_df, encoders)

    # Only use rows with valid car features for similarity
    valid_mask = (
        train_processed["makeModel_encoded"].notna()
        & train_processed["year"].notna()
        & train_processed["mileage_numeric"].notna()
        & train_processed["transmission_encoded"].notna()
    )
    train_processed = train_processed[valid_mask]
    train_df_valid = train_df.loc[train_processed.index]

    # Get encoded features for input
    input_vals = input_features[feature_cols].values.reshape(1, -1)

    # Get encoded features for train set
    train_vals = train_processed[feature_cols].values

    # Calculate distances
    distances = euclidean_distances(input_vals, train_vals)[0]

    # Get indices of k nearest neighbors
    nearest_indices = np.argsort(distances)[:k]

    # Return similar listings with key details
    similar_listings = []
    for idx in nearest_indices:
        row = train_df_valid.iloc[idx]
        similar_listings.append(
            {
                "year": int(row["year"]) if pd.notna(row["year"]) else None,
                "makeModel": row["makeModel"],
                "mileage": row["mileage"],
                "transmission": row["transmission"]
                if pd.notna(row["transmission"])
                else "Unknown",
                "price": float(row["price"]) if pd.notna(row["price"]) else None,
                "bidCount": int(row["bidCount"]) if pd.notna(row["bidCount"]) else 0,
                "commentCount": int(row["commentCount"])
                if pd.notna(row["commentCount"])
                else 0,
                "status": row["status"] if "status" in row else "unknown",
                "saleDate": row["saleDate"] if "saleDate" in row else None,
                "distance": float(distances[idx]),  # Similarity metric
            }
        )

    return similar_listings


def predict_and_explain(input_data, model, encoders, feature_cols, train_df, k=5):
    """Make prediction and generate LLM explanation with similar listings."""

    # Preprocess and encode input
    df = preprocess_input(input_data, encoders)
    df = prepare_features_for_prediction(df, encoders)

    # Get prediction
    X = df[feature_cols].values
    prediction = model.predict(X)[0]

    # Find similar listings
    similar = find_similar_listings(df, train_df, encoders, feature_cols, k=k)

    # Format input details for LLM
    input_dict = (
        input_data if isinstance(input_data, dict) else input_data.to_dict("records")[0]
    )

    # Build prompt for LLM
    car_description = f"""
Year: {input_dict.get("year", "Unknown")}
Make/Model: {input_dict.get("makeModel", "Unknown")}
Mileage: {input_dict.get("mileage", "Unknown")}
Transmission: {input_dict.get("transmission", "Unknown")}
No Reserve: {"Yes" if input_dict.get("noReserve") else "No"}
Seller Type: {input_dict.get("sellerType", "Unknown")}
Location: {input_dict.get("location", "Unknown")}
Bid Count: {input_dict.get("bidCount", 0)}
Comment Count: {input_dict.get("commentCount", 0)}
"""

    similar_description = "\n".join(
        [
            f"• {s['year']} {s['makeModel']} - {s['mileage']} miles, {s['transmission']} - "
            f"Sold for ${s['price']:,.0f} ({s['bidCount']} bids, {s['commentCount']} comments)"
            for s in similar
            if s["price"] is not None  # Only include items with valid prices
        ]
    )

    prompt = f"""You are a classic car auction expert analyzing BringATrailer listings.

A car with these specifications is predicted to sell for ${prediction:,.0f}:

{car_description}

Here are similar cars that recently sold on BringATrailer:
{similar_description}

Provide a brief explanation (2-3 sentences) of why this car's predicted price makes sense given:
1. The car's characteristics (year, mileage, condition indicators)
2. Comparable recent sales prices
3. Market demand signals (bid/comment activity)

Be specific with price ranges when referencing similar cars."""

    # Call LLM
    client = get_llm_client()
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b:free",  # OpenRouter OSS model
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
    )
    explanation = response.choices[0].message.content
    return {
        "prediction": prediction,
        "explanation": explanation,
        "similar_listings": similar,
        "input": input_dict,
        "timestamp": datetime.now().isoformat(),
    }


def main():
    print("=== Car Price Prediction with LLM Explanation ===\n")

    # Load model and data
    print("Loading model, data, and artifacts...")
    model = joblib.load("results/sklearn_model.pkl")
    encoders = joblib.load("results/sklearn_encoders.pkl")
    train_df = pd.read_parquet("results/train.parquet")

    with open("results/sklearn_model_config.json", "r") as f:
        config = json.load(f)

    print(f"Model: {config['model_type']}")
    print(f"Test MAE: ${config['test_mae']:,.2f}")
    print(f"Test R²: {config['test_r2']:.4f}\n")

    # Example cars to predict
    examples = [
        {
            "year": 2015,
            "makeModel": "Porsche 991 911 (Non-Turbo/GT2/GT3)",
            "mileage": "25000",
            "transmission": "Manual",
            "noReserve": True,
            "commentCount": 50,
            "bidCount": 30,
            "location": "Los Angeles, California",
            "sellerType": "private",
        },
        {
            "year": 1967,
            "makeModel": "Ford Mustang",
            "mileage": "50000",
            "transmission": "Manual",
            "noReserve": False,
            "commentCount": 100,
            "bidCount": 45,
            "location": "Detroit, Michigan",
            "sellerType": "dealer",
        },
        {
            "year": 2020,
            "makeModel": "BMW M440i",
            "mileage": "15000",
            "transmission": "Automatic",
            "noReserve": True,
            "commentCount": 25,
            "bidCount": 20,
            "location": "New York, New York",
            "sellerType": "private",
        },
    ]

    # Make predictions with explanations
    for i, example in enumerate(examples, 1):
        print(f"\n{'=' * 70}")
        print(f"PREDICTION {i}: {example['year']} {example['makeModel']}")
        print(f"{'=' * 70}")

        try:
            result = predict_and_explain(
                example, model, encoders, config["feature_cols"], train_df, k=5
            )

            print(f"\n📊 Predicted Price: ${result['prediction']:,.2f}")
            print(f"\n📝 Explanation:\n{result['explanation']}")

            print("\n🔍 Similar Listings (by feature similarity):")
            for j, sim in enumerate(result["similar_listings"], 1):
                if sim["price"] is not None:
                    print(
                        f"   {j}. {sim['year']} {sim['makeModel']} - {sim['mileage']} miles, {sim['transmission']}"
                    )
                    print(
                        f"      Sold: ${sim['price']:,.0f} | {sim['bidCount']} bids, {sim['commentCount']} comments"
                    )

        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Make sure OPENROUTER_API_KEY is set and you have available credits.")


if __name__ == "__main__":
    main()
