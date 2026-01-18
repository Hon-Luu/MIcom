"""
Create XGBoost model predictions with real trained data
XGBoost for time series with feature engineering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Try to import XGBoost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except (ImportError, Exception) as e:
    HAS_XGBOOST = False
    print(f"XGBoost not available: {e}")
    print("Using GradientBoostingRegressor from sklearn as alternative...")

# Fallback to sklearn GradientBoostingRegressor
from sklearn.ensemble import GradientBoostingRegressor

def create_time_features(data, target_col='calls'):
    """Create time-based features for XGBoost"""
    features_df = data.copy()
    
    # Time-based features
    features_df['day_of_week'] = features_df.index.dayofweek
    features_df['day_of_month'] = features_df.index.day
    features_df['month'] = features_df.index.month
    features_df['quarter'] = features_df.index.quarter
    features_df['year'] = features_df.index.year
    features_df['week_of_year'] = features_df.index.isocalendar().week
    
    # Lag features
    for lag in [1, 2, 3, 7, 14, 30]:
        features_df[f'lag_{lag}'] = features_df[target_col].shift(lag)
    
    # Rolling statistics
    for window in [7, 14, 30]:
        features_df[f'rolling_mean_{window}'] = features_df[target_col].rolling(window=window).mean()
        features_df[f'rolling_std_{window}'] = features_df[target_col].rolling(window=window).std()
    
    # Exponential moving averages
    for span in [7, 14, 30]:
        features_df[f'ema_{span}'] = features_df[target_col].ewm(span=span, adjust=False).mean()
    
    return features_df

def prepare_features(train_data, test_data, target_col='calls'):
    """Prepare features for training and testing"""
    
    # Combine for feature engineering
    combined = pd.concat([train_data, test_data])
    combined_features = create_time_features(combined, target_col)
    
    # Split back
    train_features = combined_features.iloc[:len(train_data)].copy()
    test_features = combined_features.iloc[len(train_data):].copy()
    
    # Remove rows with NaN (from lag/rolling features)
    train_features = train_features.dropna()
    test_features = test_features.dropna()
    
    # Feature columns (exclude target and date index)
    feature_cols = [col for col in train_features.columns if col != target_col]
    
    return train_features, test_features, feature_cols

def train_xgboost_model(train_data, test_data, target_col='calls', 
                       n_estimators=100, max_depth=6, learning_rate=0.1):
    """Train XGBoost model and return predictions"""
    
    model_name = "XGBoost" if HAS_XGBOOST else "GradientBoosting"
    print(f"Training {model_name} model...")
    print(f"  Parameters: n_estimators={n_estimators}, max_depth={max_depth}, learning_rate={learning_rate}")
    
    # Prepare features
    print("  Creating time-based features...")
    train_features, test_features, feature_cols = prepare_features(
        train_data, test_data, target_col
    )
    
    print(f"  Using {len(feature_cols)} features: {', '.join(feature_cols[:10])}...")
    
    # Prepare training data
    X_train = train_features[feature_cols].values
    y_train = train_features[target_col].values
    
    # Prepare test data
    # Need to align test features with actual test values
    X_test = test_features[feature_cols].values
    
    # Get corresponding actual values for test
    # Need to match indices
    test_actual_indices = test_data.index.intersection(test_features.index)
    y_test = test_data.loc[test_actual_indices, target_col].values
    
    # Filter X_test to match
    test_feature_indices = test_features.index.intersection(test_actual_indices)
    X_test_aligned = test_features.loc[test_feature_indices, feature_cols].values
    
    print(f"  Training samples: {len(X_train)}, Test samples: {len(X_test_aligned)}")
    
    # Train XGBoost or GradientBoostingRegressor model
    if HAS_XGBOOST:
        print("  Fitting XGBoost model (this may take a moment)...")
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
            n_jobs=-1,
            verbosity=0  # Suppress output
        )
    else:
        print("  Fitting GradientBoostingRegressor model (XGBoost alternative)...")
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
            verbose=0
        )
    
    model.fit(X_train, y_train)
    print("  ✓ Model fitted successfully")
    
    # Make predictions
    print("  Making predictions...")
    predictions = model.predict(X_test_aligned)
    predictions = np.clip(predictions, 0, None)  # Ensure non-negative
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_test - predictions) / (y_test + 1e-8))) * 100
    r2 = r2_score(y_test, predictions)
    
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2
    }
    
    model_name = "XGBoost" if HAS_XGBOOST else "GradientBoosting"
    print(f"✓ {model_name} - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
    
    # Return predictions, actual values, dates, and model
    dates = test_feature_indices
    
    return predictions, y_test, dates, metrics, model

def plot_xgboost_actual_vs_predicted(actual_values, predictions, dates, 
                                     model, model_name='GradientBoosting', 
                                     metrics=None, figsize=(16, 10)):
    """Create comprehensive visualization for XGBoost predictions"""
    
    # Calculate residuals
    residuals = actual_values - predictions
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Actual vs Predicted Time Series (Top, full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, actual_values, label='Actual', linewidth=2.5, 
            color='#2E86AB', marker='o', markersize=4, alpha=0.8)
    ax1.plot(dates, predictions, label=f'Predicted ({model_name})', linewidth=2.5, 
            color='#A23B72', marker='s', markersize=4, alpha=0.8, linestyle='--')
    ax1.fill_between(dates, actual_values, predictions, alpha=0.3, 
                     color='gray', label='Gap')
    ax1.set_title(f'{model_name} Model: Actual vs Predicted Call Volume (REAL TRAINED MODEL)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Call Volume', fontsize=12)
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Residuals/Gap Plot (Middle Left)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(dates, residuals, linewidth=2, color='#F18F01', 
            marker='o', markersize=4, alpha=0.8)
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.fill_between(dates, 0, residuals, alpha=0.3, color='red', 
                     where=(residuals > 0), label='Over-predicted')
    ax2.fill_between(dates, 0, residuals, alpha=0.3, color='green', 
                     where=(residuals < 0), label='Under-predicted')
    ax2.set_title('Prediction Gap (Residuals)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Actual - Predicted', fontsize=11)
    ax2.set_xlabel('Date', fontsize=11)
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.tick_params(axis='x', rotation=45)
    
    # Plot 3: Residuals Distribution (Middle Right)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='#F18F01')
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax3.axvline(x=np.mean(residuals), color='red', linestyle='--', 
               linewidth=1.5, label=f'Mean: {np.mean(residuals):.1f}')
    ax3.set_title('Residuals Distribution', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Residual Value', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # Plot 4: Actual vs Predicted Scatter (Bottom Left)
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.scatter(actual_values, predictions, alpha=0.6, s=50, 
               color='#2E86AB', edgecolors='black', linewidths=0.5)
    
    # Perfect prediction line (y=x)
    min_val = min(actual_values.min(), predictions.min())
    max_val = max(actual_values.max(), predictions.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', 
            linewidth=2, label='Perfect Prediction', alpha=0.8)
    
    ax4.set_title('Actual vs Predicted Scatter', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Actual Call Volume', fontsize=11)
    ax4.set_ylabel('Predicted Call Volume', fontsize=11)
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    # Calculate and display R²
    r2 = r2_score(actual_values, predictions)
    ax4.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax4.transAxes, 
            fontsize=12, verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 5: Percentage Error Over Time (Bottom Right)
    ax5 = fig.add_subplot(gs[2, 1])
    percentage_error = (residuals / (actual_values + 1e-8)) * 100
    ax5.plot(dates, percentage_error, linewidth=2, color='#A23B72', 
            marker='o', markersize=4, alpha=0.8)
    ax5.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax5.set_title('Prediction Error (% of Actual)', fontsize=14, fontweight='bold')
    ax5.set_ylabel('Error (%)', fontsize=11)
    ax5.set_xlabel('Date', fontsize=11)
    ax5.grid(True, alpha=0.3, linestyle='--')
    ax5.tick_params(axis='x', rotation=45)
    
    # Add metrics text box
    if metrics:
        metrics_text = f"""Model: {model_name} (REAL)
RMSE: {metrics['RMSE']:.2f}
MAE:  {metrics['MAE']:.2f}
MAPE: {metrics['MAPE']:.2f}%
R²:   {metrics['R2']:.3f}"""
    else:
        metrics_text = f"Model: {model_name}"
    
    fig.text(0.99, 0.99, metrics_text, transform=fig.transFigure, 
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.suptitle(f'{model_name} Time Series Model: Comprehensive Analysis (REAL TRAINED MODEL)', 
                fontsize=18, fontweight='bold', y=0.995)
    
    model_file_name = model_name.lower().replace(' ', '_')
    output_file = f'prediction_model_{model_file_name}_real.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()
    
    return output_file

def main():
    """Generate XGBoost model predictions with real data"""
    
    print("="*70)
    model_type = "XGBOOST" if HAS_XGBOOST else "GRADIENT BOOSTING (XGBoost alternative)"
    print(f"GENERATING {model_type} MODEL PREDICTIONS (REAL TRAINED MODEL)")
    print("="*70)
    
    if not HAS_XGBOOST:
        print("\n⚠ Note: XGBoost not available (OpenMP dependency issue)")
        print("Using sklearn GradientBoostingRegressor instead (similar algorithm)")
        print("To use XGBoost: brew install libomp, then pip install --upgrade xgboost")
    
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load real data
    print("\n[1] Loading real data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'calls'})
    
    print(f"✓ Loaded {len(calls_data)} days of call volume data")
    print(f"  Date range: {calls_data.index.min().date()} to {calls_data.index.max().date()}")
    print(f"  Average daily calls: {calls_data['calls'].mean():.0f}")
    
    # Split into train and test
    split_idx = int(len(calls_data) * 0.8)
    train_data = calls_data.iloc[:split_idx]
    test_data = calls_data.iloc[split_idx:]
    
    print(f"\n[2] Data split:")
    print(f"  Training: {len(train_data)} days ({train_data.index.min().date()} to {train_data.index.max().date()})")
    print(f"  Test: {len(test_data)} days ({test_data.index.min().date()} to {test_data.index.max().date()})")
    
    # Train model
    model_type_name = "XGBoost" if HAS_XGBOOST else "GradientBoosting"
    print(f"\n[3] Training {model_type_name} model with real training data...")
    print("    Note: Using time-based features (lags, rolling stats, time features)")
    
    try:
        predictions, actual_values, dates, metrics, model = train_xgboost_model(
            train_data, test_data, 'calls',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1
        )
        
        print(f"\n[4] Generating visualization...")
        output_file = plot_xgboost_actual_vs_predicted(
            actual_values,
            predictions,
            dates,
            model=model,
            model_name=model_type_name,
            metrics=metrics
        )
        
        print("\n" + "="*70)
        print(f"SUCCESS! {model_type_name} model trained and visualized:")
        print(f"  ✓ {output_file}")
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE:  {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²:   {metrics['R2']:.3f}")
        print("\nFeatures Used:")
        print("  - Time features: day_of_week, month, quarter, etc.")
        print("  - Lag features: 1, 2, 3, 7, 14, 30 days")
        print("  - Rolling statistics: 7, 14, 30 day windows")
        print("  - Exponential moving averages: 7, 14, 30 day spans")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nIf you see OpenMP/libomp errors on macOS, try:")
        print("  brew install libomp")
        print("  Then reinstall xgboost: pip install --upgrade --force-reinstall xgboost")

if __name__ == '__main__':
    main()

