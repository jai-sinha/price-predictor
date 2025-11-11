#!/usr/bin/env python3
import json
import pandas as pd
import sys

def convert_json_to_parquet(json_path, parquet_path):
    """Convert JSON file to Parquet format."""
    print(f"Loading {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    print(f"Converting to DataFrame ({len(data)} records)...")
    df = pd.DataFrame(data)
    
    # Convert mileage to string to handle mixed types
    df['mileage'] = df['mileage'].astype(str)
    
    print(f"Saving to {parquet_path}...")
    df.to_parquet(parquet_path, index=False)
    
    print(f"✓ Saved {len(df)} records")
    print(f"Columns: {list(df.columns)}")
    print(f"\nDataFrame info:")
    print(df.info())
    print(f"\nFirst few rows:")
    print(df.head())

if __name__ == '__main__':
    convert_json_to_parquet('results/train.json', 'results/train.parquet')
    convert_json_to_parquet('results/test.json', 'results/test.parquet')
