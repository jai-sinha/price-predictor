#!/usr/bin/env python3
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime

class CarPriceDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

class PricePredictor(nn.Module):
    def __init__(self, input_size):
        super(PricePredictor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.network(x)

def preprocess_data(df):
    """Preprocess the dataframe for training."""
    df = df.copy()
    
    # Remove rows with missing price (target variable)
    df = df.dropna(subset=['price'])
    
    # Handle mileage - convert TMU to NaN
    df['mileage_numeric'] = pd.to_numeric(df['mileage'], errors='coerce')
    df['has_mileage'] = (~df['mileage_numeric'].isna()).astype(int)
    df['mileage_numeric'] = df['mileage_numeric'].fillna(0)
    
    # Fill missing year with median
    df['year'] = df['year'].fillna(df['year'].median())
    
    # Extract year from saleDate
    df['saleDate'] = pd.to_datetime(df['saleDate'], errors='coerce')
    df['saleMonth'] = df['saleDate'].dt.month.fillna(0).astype(int)
    df['saleDayOfWeek'] = df['saleDate'].dt.dayofweek.fillna(0).astype(int)
    
    # Fill auctionYear with year from saleDate or median
    df['auctionYear'] = df['auctionYear'].fillna(df['saleDate'].dt.year).fillna(df['auctionYear'].median())
    
    # Parse location to get state
    df['state'] = df['location'].str.split(',').str[-1].str.strip().str.split().str[0]
    df['state'] = df['state'].fillna('Unknown')
    
    # Fill missing transmission
    df['transmission'] = df['transmission'].fillna('Unknown')
    
    # Convert boolean noReserve to int
    df['noReserve'] = df['noReserve'].astype(int)
    
    # Convert sellerType to binary (private=0, dealer=1)
    df['sellerType'] = df['sellerType'].fillna('private')
    df['sellerType'] = (df['sellerType'] == 'dealer').astype(int)
    
    # Fill makeModel
    df['makeModel'] = df['makeModel'].fillna('Unknown')
    
    return df

def prepare_features(train_df, test_df):
    """Prepare features and encode categorical variables."""
    # Categorical features to encode
    categorical_features = ['makeModel', 'transmission', 'state']
    
    # Fit encoders on training data
    encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        train_df[f'{col}_encoded'] = le.fit_transform(train_df[col].fillna('Unknown'))
        # Handle unseen categories in test set
        test_df[f'{col}_encoded'] = test_df[col].fillna('Unknown').apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )
        encoders[col] = le
    
    # Select features for modeling
    feature_cols = [
        'year', 'mileage_numeric', 'has_mileage', 'noReserve',
        'commentCount', 'bidCount', 'auctionYear', 'sellerType',
        'saleMonth', 'saleDayOfWeek',
        'makeModel_encoded', 'transmission_encoded', 'state_encoded'
    ]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['price'].values
    
    X_test = test_df[feature_cols].values
    y_test = test_df['price'].values
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, y_train, X_test, y_test, feature_cols, scaler, encoders

def train_model(X_train, y_train, X_test, y_test, epochs=100, batch_size=64, lr=0.001):
    """Train the PyTorch model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Log scale the target to stabilize training
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    
    # Create datasets
    train_dataset = CarPriceDataset(X_train, y_train_log)
    test_dataset = CarPriceDataset(X_test, y_test_log)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialize model
    model = PricePredictor(X_train.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # Training loop
    train_losses = []
    test_losses = []
    
    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(features).squeeze()
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for features, targets in test_loader:
                features, targets = features.to(device), targets.to(device)
                outputs = model(features).squeeze()
                loss = criterion(outputs, targets)
                test_loss += loss.item()
        
        test_loss /= len(test_loader)
        test_losses.append(test_loss)
        scheduler.step(test_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")
    
    return model, train_losses, test_losses, device, y_test

def evaluate_model(model, X_test, y_test, device):
    """Evaluate the model and return predictions."""
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        predictions_log = model(X_test_tensor).cpu().numpy().squeeze()
    
    # Convert back from log scale
    predictions = np.expm1(predictions_log)
    
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print(f"\n=== Model Performance ===")
    print(f"MAE: ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    
    return predictions, mae, rmse, r2

def plot_results(train_losses, test_losses, y_test, predictions):
    """Create visualization plots."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss curves
    axes[0, 0].plot(train_losses, label='Train Loss')
    axes[0, 0].plot(test_losses, label='Test Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss (MSE)')
    axes[0, 0].set_title('Training and Test Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Predictions vs Actual
    axes[0, 1].scatter(y_test, predictions, alpha=0.5)
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Actual Price ($)')
    axes[0, 1].set_ylabel('Predicted Price ($)')
    axes[0, 1].set_title('Predictions vs Actual')
    axes[0, 1].grid(True)
    
    # Residuals
    residuals = y_test - predictions
    axes[1, 0].scatter(predictions, residuals, alpha=0.5)
    axes[1, 0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 0].set_xlabel('Predicted Price ($)')
    axes[1, 0].set_ylabel('Residuals ($)')
    axes[1, 0].set_title('Residual Plot')
    axes[1, 0].grid(True)
    
    # Distribution of errors
    axes[1, 1].hist(residuals, bins=50, edgecolor='black')
    axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1, 1].set_xlabel('Residuals ($)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of Prediction Errors')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('results/model_performance.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved performance plots to results/model_performance.png")

def main():
    print("=== Car Price Prediction Model Training ===\n")
    
    # Load data
    print("Loading data...")
    train_df = pd.read_parquet('results/train.parquet')
    test_df = pd.read_parquet('results/test.parquet')
    
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Preprocess
    print("\nPreprocessing data...")
    train_df = preprocess_data(train_df)
    test_df = preprocess_data(test_df)
    
    # Prepare features
    print("Preparing features...")
    X_train, y_train, X_test, y_test, feature_cols, scaler, encoders = prepare_features(train_df, test_df)
    
    print(f"Feature count: {len(feature_cols)}")
    print(f"Features: {feature_cols}")
    
    # Train model
    model, train_losses, test_losses, device, y_test = train_model(
        X_train, y_train, X_test, y_test,
        epochs=100, batch_size=64, lr=0.001
    )
    
    # Evaluate
    predictions, mae, rmse, r2 = evaluate_model(model, X_test, y_test, device)
    
    # Plot results
    plot_results(train_losses, test_losses, y_test, predictions)
    
    # Save model and artifacts
    print("\nSaving model and artifacts...")
    torch.save(model.state_dict(), 'results/model.pth')
    
    # Save model config
    config = {
        'feature_cols': feature_cols,
        'input_size': len(feature_cols),
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'trained_at': datetime.now().isoformat()
    }
    with open('results/model_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✓ Saved model to results/model.pth")
    print(f"✓ Saved config to results/model_config.json")
    print("\n=== Training Complete ===")

if __name__ == '__main__':
    main()
