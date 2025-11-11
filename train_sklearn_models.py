#!/usr/bin/env python3
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from datetime import datetime
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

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
    
    # Extract features from saleDate (auctionYear removed - redundant with saleDate)
    df['saleDate'] = pd.to_datetime(df['saleDate'], errors='coerce')
    df['saleMonth'] = df['saleDate'].dt.month.fillna(0).astype(int)
    df['saleDayOfWeek'] = df['saleDate'].dt.dayofweek.fillna(0).astype(int)
    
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
    categorical_features = ['transmission', 'state']
    
    # Fit encoders on training data (for non-target-encoded features)
    encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        train_df[f'{col}_encoded'] = le.fit_transform(train_df[col].fillna('Unknown'))
        # Handle unseen categories in test set
        test_df[f'{col}_encoded'] = test_df[col].fillna('Unknown').apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )
        encoders[col] = le
    
    # TARGET ENCODE makeModel (mean price per model)
    # This is better than label encoding because the number has semantic meaning
    makeModel_means = train_df.groupby('makeModel')['price'].mean()
    train_df['makeModel_encoded'] = train_df['makeModel'].map(makeModel_means)
    test_df['makeModel_encoded'] = test_df['makeModel'].map(makeModel_means)
    
    # Fill unknown models with overall mean
    train_mean = train_df['price'].mean()
    train_df['makeModel_encoded'].fillna(train_mean, inplace=True)
    test_df['makeModel_encoded'].fillna(train_mean, inplace=True)
    
    encoders['makeModel'] = makeModel_means
    
    # Select features for modeling - PRIORITY ORDER
    # auctionYear REMOVED - 0% importance, 100% redundant with saleDate
    # makeModel now uses TARGET ENCODING (much better than label encoding)
    # Priority 1: make/model, year, mileage, transmission
    # Priority 2: bidding activity (bids, comments)
    # Priority 3: auction context (noReserve, seller, location, timing)
    feature_cols = [
        # Priority 1 - Core vehicle characteristics
        'makeModel_encoded',  # Now target-encoded (mean price per model)
        'year',
        'mileage_numeric',
        'has_mileage',
        'transmission_encoded',
        # Priority 2 - Market demand indicators
        'bidCount',
        'commentCount',
        # Priority 3 - Auction context
        'noReserve',
        'sellerType',
        'state_encoded',
        'saleMonth',
        'saleDayOfWeek',
    ]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['price'].values
    
    X_test = test_df[feature_cols].values
    y_test = test_df['price'].values
    
    return X_train, y_train, X_test, y_test, feature_cols, encoders

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and compare performance."""
    # Define models with improved hyperparameters
    models = {
        'Random Forest': RandomForestRegressor(
            n_estimators=200,
            max_depth=25,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ),
    }
    
    # Add XGBoost if available - often performs better than standard GBM
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        print("✓ XGBoost available and added to model comparison")
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # Metrics
        train_mae = mean_absolute_error(y_train, train_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        results[name] = {
            'model': model,
            'train_pred': train_pred,
            'test_pred': test_pred,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_r2': train_r2,
            'test_r2': test_r2
        }
        
        print(f"  Train MAE: ${train_mae:,.2f} | Test MAE: ${test_mae:,.2f}")
        print(f"  Train RMSE: ${train_rmse:,.2f} | Test RMSE: ${test_rmse:,.2f}")
        print(f"  Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
    
    # Select best model based on test R²
    best_model_name = max(results.keys(), key=lambda k: results[k]['test_r2'])
    print(f"\n✓ Best model: {best_model_name}")
    
    return results, best_model_name

def plot_results(results, y_test, best_model_name, feature_cols, X_train):
    """Create visualization plots."""
    fig = plt.figure(figsize=(20, 12))
    
    # Model comparison
    ax1 = plt.subplot(2, 3, 1)
    model_names = list(results.keys())
    test_maes = [results[m]['test_mae'] for m in model_names]
    bars = ax1.bar(model_names, test_maes)
    bars[model_names.index(best_model_name)].set_color('green')
    ax1.set_ylabel('Test MAE ($)')
    ax1.set_title('Model Comparison - MAE')
    ax1.tick_params(axis='x', rotation=45)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    ax2 = plt.subplot(2, 3, 2)
    test_r2s = [results[m]['test_r2'] for m in model_names]
    bars = ax2.bar(model_names, test_r2s)
    bars[model_names.index(best_model_name)].set_color('green')
    ax2.set_ylabel('Test R² Score')
    ax2.set_title('Model Comparison - R² Score')
    ax2.tick_params(axis='x', rotation=45)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Best model - Predictions vs Actual
    best_pred = results[best_model_name]['test_pred']
    ax3 = plt.subplot(2, 3, 3)
    ax3.scatter(y_test, best_pred, alpha=0.5)
    ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax3.set_xlabel('Actual Price ($)')
    ax3.set_ylabel('Predicted Price ($)')
    ax3.set_title(f'{best_model_name} - Predictions vs Actual')
    ax3.grid(True)
    
    # Residuals
    residuals = y_test - best_pred
    ax4 = plt.subplot(2, 3, 4)
    ax4.scatter(best_pred, residuals, alpha=0.5)
    ax4.axhline(y=0, color='r', linestyle='--', lw=2)
    ax4.set_xlabel('Predicted Price ($)')
    ax4.set_ylabel('Residuals ($)')
    ax4.set_title(f'{best_model_name} - Residual Plot')
    ax4.grid(True)
    
    # Distribution of errors
    ax5 = plt.subplot(2, 3, 5)
    ax5.hist(residuals, bins=50, edgecolor='black')
    ax5.axvline(x=0, color='r', linestyle='--', lw=2)
    ax5.set_xlabel('Residuals ($)')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Distribution of Prediction Errors')
    ax5.grid(True)
    
    # Feature importance (if available)
    ax6 = plt.subplot(2, 3, 6)
    best_model = results[best_model_name]['model']
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Show top features with priority labels
        ax6.barh(range(len(indices)), importances[indices])
        ax6.set_yticks(range(len(indices)))
        
        # Add priority annotations
        labels = []
        for i in indices:
            col = feature_cols[i]
            # Mark priority features
            if i < 5:  # First 5 features are Priority 1
                labels.append(f'★ {col}')
            elif i < 7:  # Next 2 are Priority 2
                labels.append(f'⬩ {col}')
            else:  # Rest are Priority 3
                labels.append(f'  {col}')
        
        ax6.set_yticklabels(labels)
        ax6.set_xlabel('Importance')
        ax6.set_title('Feature Importances\n★ Priority 1  ⬩ Priority 2')
        ax6.invert_yaxis()
    else:
        ax6.text(0.5, 0.5, 'Feature importance\nnot available\nfor this model', 
                ha='center', va='center', fontsize=12)
        ax6.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/sklearn_model_performance.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved performance plots to results/sklearn_model_performance.png")

def main():
    print("=== Car Price Prediction with Scikit-learn ===\n")
    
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
    
    print(f"Train samples after cleaning: {len(train_df)}")
    print(f"Test samples after cleaning: {len(test_df)}")
    
    # Prepare features
    print("\nPreparing features...")
    X_train, y_train, X_test, y_test, feature_cols, encoders = prepare_features(train_df, test_df)
    
    print(f"Feature count: {len(feature_cols)}")
    print(f"\n=== Feature Priority Order ===")
    print("Priority 1 (Core vehicle characteristics):")
    print("  - makeModel, year, mileage, transmission")
    print("Priority 2 (Market demand indicators):")
    print("  - bidCount, commentCount")
    print("Priority 3 (Auction context):")
    print("  - noReserve, sellerType, location, timing")
    print(f"\nActual feature order: {feature_cols}")
    print(f"Removed: auctionYear (0% importance - redundant with saleDate)")
    print(f"\nPrice statistics:")
    print(f"  Train: mean=${y_train.mean():,.2f}, median=${np.median(y_train):,.2f}, std=${y_train.std():,.2f}")
    print(f"  Test: mean=${y_test.mean():,.2f}, median=${np.median(y_test):,.2f}, std=${y_test.std():,.2f}")
    
    # Train models
    results, best_model_name = train_models(X_train, y_train, X_test, y_test)
    
    # Plot results
    plot_results(results, y_test, best_model_name, feature_cols, X_train)
    
    # Save best model
    print("\nSaving model and artifacts...")
    best_model = results[best_model_name]['model']
    joblib.dump(best_model, 'results/sklearn_model.pkl')
    
    # Save model config
    config = {
        'model_type': best_model_name,
        'feature_cols': feature_cols,
        'test_mae': float(results[best_model_name]['test_mae']),
        'test_rmse': float(results[best_model_name]['test_rmse']),
        'test_r2': float(results[best_model_name]['test_r2']),
        'trained_at': datetime.now().isoformat()
    }
    with open('results/sklearn_model_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Save encoders
    joblib.dump(encoders, 'results/sklearn_encoders.pkl')
    
    print(f"✓ Saved model to results/sklearn_model.pkl")
    print(f"✓ Saved config to results/sklearn_model_config.json")
    print(f"✓ Saved encoders to results/sklearn_encoders.pkl")
    print("\n=== Training Complete ===")

if __name__ == '__main__':
    main()
