"""
Create visualization with REAL model predictions using simple models
Uses linear regression and moving averages which are stable
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def create_features(data, target_col='calls'):
    """Create simple time-based features"""
    features_df = data.copy()
    features_df['day_of_week'] = features_df.index.dayofweek
    features_df['day_of_month'] = features_df.index.day
    features_df['month'] = features_df.index.month
    features_df['lag_1'] = features_df[target_col].shift(1)
    features_df['lag_7'] = features_df[target_col].shift(7)
    features_df['rolling_mean_7'] = features_df[target_col].rolling(window=7).mean()
    features_df = features_df.dropna()
    return features_df

def train_simple_linear_model(train_data, test_data, target_col='calls'):
    """Train a simple linear regression model with time features"""
    print("Training simple linear regression model...")
    
    # Create features
    train_features = create_features(train_data, target_col)
    test_features = create_features(test_data, target_col)
    
    # Feature columns
    feature_cols = ['day_of_week', 'day_of_month', 'month', 
                   'lag_1', 'lag_7', 'rolling_mean_7']
    
    # Ensure we have overlapping dates for lag features
    X_train = train_features[feature_cols].values
    y_train = train_features[target_col].values
    
    # For test, we need to handle missing lags
    # Fill with last known values
    test_data_filled = test_data.copy()
    last_train_value = train_data[target_col].iloc[-1]
    last_train_values_7 = train_data[target_col].iloc[-7:].values
    
    # Create test features manually
    test_features_list = []
    test_indices = []
    
    for idx, date in enumerate(test_data.index):
        # Try to get from test_features if available
        if date in test_features.index:
            row = test_features.loc[date]
            features = [row[c] for c in feature_cols]
            test_features_list.append(features)
            test_indices.append(idx)
        else:
            # Create features with fallback values
            day_of_week = date.dayofweek
            day_of_month = date.day
            month = date.month
            lag_1 = test_data[target_col].iloc[idx-1] if idx > 0 else last_train_value
            lag_7 = test_data[target_col].iloc[idx-7] if idx >= 7 else last_train_values_7[-idx-1] if idx < 7 else last_train_value
            rolling_mean_7 = test_data[target_col].iloc[max(0, idx-7):idx].mean() if idx > 0 else train_data[target_col].tail(7).mean()
            features = [day_of_week, day_of_month, month, lag_1, lag_7, rolling_mean_7]
            test_features_list.append(features)
            test_indices.append(idx)
    
    X_test = np.array(test_features_list)
    y_test = test_data[target_col].values[test_indices]
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predict
    predictions = model.predict(X_test)
    predictions = np.clip(predictions, 0, None)  # Ensure non-negative
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mape = np.mean(np.abs((y_test - predictions) / (y_test + 1e-8))) * 100
    r2 = r2_score(y_test, predictions)
    
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2
    }
    
    print(f"✓ Linear Regression - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
    
    return predictions, metrics, test_data.index[test_indices]

def train_moving_average_model(train_data, test_data, target_col='calls', window=7):
    """Train a simple moving average model"""
    print(f"Training {window}-day moving average model...")
    
    # Calculate rolling mean from training data
    train_ma = train_data[target_col].rolling(window=window).mean()
    last_ma = train_ma.iloc[-window:].mean()
    
    # For predictions, use expanding window from training + test
    # Simple approach: use average of last window days
    predictions = []
    for i in range(len(test_data)):
        if i < window:
            # Use training data + what we've seen in test
            lookback = pd.concat([train_data[target_col].tail(window-i), 
                                 pd.Series(test_data[target_col].iloc[:i])])
        else:
            lookback = test_data[target_col].iloc[i-window:i]
        predictions.append(lookback.mean())
    
    predictions = np.array(predictions)
    actual = test_data[target_col].values
    
    # Calculate metrics
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mape = np.mean(np.abs((actual - predictions) / (actual + 1e-8))) * 100
    r2 = r2_score(actual, predictions)
    
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2
    }
    
    print(f"✓ Moving Average - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
    
    return predictions, metrics

def plot_actual_vs_predicted(actual_values, predictions, dates, 
                             model_name='Model', metrics=None, 
                             figsize=(16, 10)):
    """Create comprehensive visualization"""
    
    residuals = actual_values - predictions
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Actual vs Predicted Time Series
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, actual_values, label='Actual', linewidth=2.5, 
            color='#2E86AB', marker='o', markersize=4, alpha=0.8)
    ax1.plot(dates, predictions, label='Predicted', linewidth=2.5, 
            color='#A23B72', marker='s', markersize=4, alpha=0.8, linestyle='--')
    ax1.fill_between(dates, actual_values, predictions, alpha=0.3, 
                     color='gray', label='Gap')
    ax1.set_title(f'{model_name} Model: Actual vs Predicted Call Volume (REAL DATA)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Call Volume', fontsize=12)
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Residuals/Gap Plot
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
    
    # Plot 3: Residuals Distribution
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
    
    # Plot 4: Actual vs Predicted Scatter
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.scatter(actual_values, predictions, alpha=0.6, s=50, 
               color='#2E86AB', edgecolors='black', linewidths=0.5)
    
    min_val = min(actual_values.min(), predictions.min())
    max_val = max(actual_values.max(), predictions.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', 
            linewidth=2, label='Perfect Prediction', alpha=0.8)
    
    ax4.set_title('Actual vs Predicted Scatter', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Actual Call Volume', fontsize=11)
    ax4.set_ylabel('Predicted Call Volume', fontsize=11)
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    r2 = r2_score(actual_values, predictions)
    ax4.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax4.transAxes, 
            fontsize=12, verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 5: Percentage Error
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
    
    plt.suptitle('Time Series Prediction Model: Comprehensive Analysis (REAL MODEL PREDICTIONS)', 
                fontsize=18, fontweight='bold', y=0.995)
    
    output_file = f'prediction_model_{model_name.lower().replace(" ", "_")}_real.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()
    
    return output_file

def main():
    print("="*70)
    print("GENERATING REAL PREDICTION VISUALIZATIONS")
    print("="*70)
    
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load real data
    print("\n[1] Loading real data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'calls'})
    
    # Split train/test
    split_idx = int(len(calls_data) * 0.8)
    train_data = calls_data.iloc[:split_idx]
    test_data = calls_data.iloc[split_idx:]
    
    print(f"✓ Train: {len(train_data)} days, Test: {len(test_data)} days")
    
    # Train models with REAL predictions
    output_files = []
    
    # Linear Regression
    print("\n[2] Training Linear Regression model...")
    try:
        predictions, metrics, dates = train_simple_linear_model(
            train_data, test_data, 'calls'
        )
        output_file = plot_actual_vs_predicted(
            test_data['calls'].values[:len(predictions)],
            predictions,
            dates,
            model_name='Linear Regression',
            metrics=metrics
        )
        output_files.append(output_file)
    except Exception as e:
        print(f"✗ Linear Regression failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Moving Average
    print("\n[3] Training Moving Average model...")
    try:
        predictions, metrics = train_moving_average_model(
            train_data, test_data, 'calls', window=7
        )
        output_file = plot_actual_vs_predicted(
            test_data['calls'].values,
            predictions,
            test_data.index,
            model_name='Moving Average',
            metrics=metrics
        )
        output_files.append(output_file)
    except Exception as e:
        print(f"✗ Moving Average failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("COMPLETE! Generated REAL prediction visualizations:")
    for f in output_files:
        print(f"  ✓ {f}")
    print("="*70)

if __name__ == '__main__':
    main()

