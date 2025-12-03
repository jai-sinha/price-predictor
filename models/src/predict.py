#!/usr/bin/env python3
"""
Script to make predictions using the trained model.
"""
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

def preprocess_input(data, encoders):
    """Preprocess a single input or dataframe for prediction."""
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()
    
    # Handle mileage
    df['mileage_numeric'] = pd.to_numeric(df['mileage'], errors='coerce')
    df['has_mileage'] = (~df['mileage_numeric'].isna()).astype(int)
    df['mileage_numeric'] = df['mileage_numeric'].fillna(0)
    
    # Fill missing year
    if 'year' not in df.columns or df['year'].isna().any():
        df['year'] = df.get('year', 2020)
    
    # Handle dates
    if 'saleDate' in df.columns:
        df['saleDate'] = pd.to_datetime(df['saleDate'], errors='coerce')
        df['saleMonth'] = df['saleDate'].dt.month.fillna(0).astype(int)
        df['saleDayOfWeek'] = df['saleDate'].dt.dayofweek.fillna(0).astype(int)
    else:
        df['saleMonth'] = 0
        df['saleDayOfWeek'] = 0
    
    # Handle auctionYear
    if 'auctionYear' not in df.columns:
        df['auctionYear'] = datetime.now().year
    
    # Parse location to get state
    if 'location' in df.columns:
        df['state'] = df['location'].str.split(',').str[-1].str.strip().str.split().str[0]
    else:
        df['state'] = 'Unknown'
    df['state'] = df['state'].fillna('Unknown')
    
    # Handle transmission
    if 'transmission' not in df.columns:
        df['transmission'] = 'Unknown'
    df['transmission'] = df['transmission'].fillna('Unknown')
    
    # Convert boolean noReserve to int
    if 'noReserve' not in df.columns:
        df['noReserve'] = False
    df['noReserve'] = df['noReserve'].astype(int)
    
    # Handle sellerType
    if 'sellerType' not in df.columns:
        df['sellerType'] = 'private'
    df['sellerType'] = df['sellerType'].fillna('private')
    df['sellerType'] = (df['sellerType'] == 'dealer').astype(int)
    
    # Handle makeModel
    if 'makeModel' not in df.columns:
        df['makeModel'] = 'Unknown'
    df['makeModel'] = df['makeModel'].fillna('Unknown')
    
    # Default values for other fields
    if 'commentCount' not in df.columns:
        df['commentCount'] = 0
    if 'bidCount' not in df.columns:
        df['bidCount'] = 0
    
    # Encode categorical features
    for col, encoder in encoders.items():
        df[f'{col}_encoded'] = df[col].apply(
            lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
        )
    
    return df

def predict_price(model, data, encoders, feature_cols):
    """Make a price prediction."""
    df = preprocess_input(data, encoders)
    X = df[feature_cols].values
    prediction = model.predict(X)
    return prediction[0] if len(prediction) == 1 else prediction

def main():
    # Load model and artifacts
    print("Loading model and artifacts...")
    model = joblib.load('results/sklearn_model.pkl')
    encoders = joblib.load('results/sklearn_encoders.pkl')
    
    with open('results/sklearn_model_config.json', 'r') as f:
        config = json.load(f)
    
    print(f"Model type: {config['model_type']}")
    print(f"Test MAE: ${config['test_mae']:,.2f}")
    print(f"Test R²: {config['test_r2']:.4f}")
    
    # Example predictions
    print("\n=== Example Predictions ===\n")
    
    examples = [
        {
            'year': 2015,
            'makeModel': 'Porsche',
            'mileage': '25000',
            'transmission': 'Manual',
            'noReserve': True,
            'commentCount': 50,
            'bidCount': 30,
            'auctionYear': 2025,
            'location': 'Los Angeles, California 90001',
            'sellerType': 'private'
        },
        {
            'year': 1967,
            'makeModel': 'Ford Mustang',
            'mileage': '50000',
            'transmission': 'Manual',
            'noReserve': False,
            'commentCount': 100,
            'bidCount': 45,
            'auctionYear': 2025,
            'location': 'Detroit, Michigan 48201',
            'sellerType': 'dealer'
        },
        {
            'year': 2020,
            'makeModel': 'BMW',
            'mileage': '15000',
            'transmission': 'Automatic',
            'noReserve': True,
            'commentCount': 25,
            'bidCount': 20,
            'auctionYear': 2025,
            'location': 'New York, New York 10001',
            'sellerType': 'private'
        }
    ]
    
    for i, example in enumerate(examples, 1):
        prediction = predict_price(model, example, encoders, config['feature_cols'])
        print(f"Example {i}:")
        print(f"  {example['year']} {example['makeModel']}")
        print(f"  {example['mileage']} miles, {example['transmission']}")
        print(f"  {example['bidCount']} bids, {example['commentCount']} comments")
        print(f"  Predicted Price: ${prediction:,.2f}\n")

if __name__ == '__main__':
    main()
