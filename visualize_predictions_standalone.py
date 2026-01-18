"""
Standalone script to generate prediction visualizations
Trains ARIMA and Prophet models directly without importing problematic modules
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import only what we need
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_pred, y_true)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2
    }

def train_arima_model(train_data, test_data, target_col='value', order=(5, 1, 0)):
    """Train ARIMA model and return predictions"""
    print(f"Training ARIMA({order[0]},{order[1]},{order[2]})...")
    
    try:
        model = ARIMA(train_data[target_col], order=order)
        fitted_model = model.fit()
        
        # Make predictions
        forecast = fitted_model.forecast(steps=len(test_data))
        forecast_values = forecast.values if hasattr(forecast, 'values') else np.array(forecast)
        
        # Calculate metrics
        metrics = calculate_metrics(test_data[target_col].values, forecast_values)
        
        print(f"✓ ARIMA - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
        
        return forecast_values, metrics
    except Exception as e:
        print(f"✗ ARIMA failed: {e}")
        raise

def train_prophet_model(train_data, test_data, target_col='value'):
    """Train Prophet model and return predictions"""
    print("Training Prophet model...")
    
    # Prepare data for Prophet
    prophet_train = pd.DataFrame({
        'ds': train_data.index,
        'y': train_data[target_col].values
    })
    
    prophet_test = pd.DataFrame({
        'ds': test_data.index
    })
    
    # Initialize and fit model
    model = Prophet(yearly_seasonality=True, 
                  weekly_seasonality=True,
                  daily_seasonality=False)
    
    model.fit(prophet_train)
    
    # Make predictions
    forecast = model.predict(prophet_test)
    predictions = forecast['yhat'].values
    
    # Calculate metrics
    metrics = calculate_metrics(test_data[target_col].values, predictions)
    
    print(f"✓ Prophet - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
    
    return predictions, metrics

def plot_actual_vs_predicted_with_gap(actual_values, predictions, dates, 
                                       model_name='Model', metrics=None, 
                                       figsize=(16, 10)):
    """
    Create comprehensive visualization showing:
    1. Actual vs Predicted time series
    2. Gap/Residuals plot
    3. Actual vs Predicted scatter plot
    """
    
    # Calculate residuals/gap
    residuals = actual_values - predictions
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Actual vs Predicted Time Series (Top, full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, actual_values, label='Actual', linewidth=2.5, 
            color='#2E86AB', marker='o', markersize=4, alpha=0.8)
    ax1.plot(dates, predictions, label='Predicted', linewidth=2.5, 
            color='#A23B72', marker='s', markersize=4, alpha=0.8, linestyle='--')
    ax1.fill_between(dates, actual_values, predictions, alpha=0.3, 
                     color='gray', label='Gap')
    ax1.set_title(f'{model_name} Model: Actual vs Predicted Call Volume', 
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
    
    # Plot 5: Residuals Over Time (Percentage) (Bottom Right)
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
        metrics_text = f"""Model: {model_name}
RMSE: {metrics['RMSE']:.2f}
MAE:  {metrics['MAE']:.2f}
MAPE: {metrics['MAPE']:.2f}%
R²:   {metrics['R2']:.3f}"""
    else:
        metrics_text = f"Model: {model_name}"
    
    fig.text(0.99, 0.99, metrics_text, transform=fig.transFigure, 
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.suptitle('Time Series Prediction Model: Comprehensive Analysis', 
                fontsize=18, fontweight='bold', y=0.995)
    
    output_file = f'prediction_model_{model_name.lower()}_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()
    
    return output_file

def main():
    """Generate prediction visualizations"""
    
    print("="*70)
    print("GENERATING PREDICTION MODEL VISUALIZATIONS")
    print("="*70)
    
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load calls data
    print("\n[1] Loading calls data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    print(f"✓ Loaded {len(calls_df)} call records")
    
    # Prepare data for prediction
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'value'})
    
    # Split into train and test
    split_idx = int(len(calls_data) * 0.8)
    calls_train = calls_data.iloc[:split_idx]
    calls_test = calls_data.iloc[split_idx:]
    
    print(f"✓ Training data: {len(calls_train)} days ({calls_train.index.min().date()} to {calls_train.index.max().date()})")
    print(f"✓ Test data: {len(calls_test)} days ({calls_test.index.min().date()} to {calls_test.index.max().date()})")
    
    # Train models and generate visualizations
    print("\n[2] Training models and generating visualizations...")
    
    output_files = []
    
    # Train ARIMA first
    print("\n--- Training ARIMA Model ---")
    try:
        # Try simpler ARIMA order first to avoid numerical issues
        arima_predictions, arima_metrics = train_arima_model(
            calls_train, calls_test, 'value', order=(2, 1, 0)
        )
        
        print(f"\n--- Generating ARIMA visualization ---")
        output_file = plot_actual_vs_predicted_with_gap(
            calls_test['value'].values,
            arima_predictions,
            calls_test.index,
            model_name='ARIMA',
            metrics=arima_metrics
        )
        output_files.append(output_file)
        print(f"✓ ARIMA visualization complete")
    except Exception as e:
        print(f"⚠ ARIMA failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Train Prophet (may be unstable, skip if needed)
    # Temporarily disabled to test ARIMA first
    USE_PROPHET = False  # Set to True to enable Prophet
    if USE_PROPHET:
        print("\n--- Training Prophet Model ---")
        try:
            prophet_predictions, prophet_metrics = train_prophet_model(
                calls_train, calls_test, 'value'
            )
            
            print(f"\n--- Generating Prophet visualization ---")
            output_file = plot_actual_vs_predicted_with_gap(
                calls_test['value'].values,
                prophet_predictions,
                calls_test.index,
                model_name='Prophet',
                metrics=prophet_metrics
            )
            output_files.append(output_file)
            print(f"✓ Prophet visualization complete")
        except Exception as e:
            print(f"⚠ Prophet failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*70)
    print("VISUALIZATION GENERATION COMPLETE!")
    print("="*70)
    print(f"\nGenerated {len(output_files)} visualization file(s):")
    for f in output_files:
        print(f"  - {f}")

if __name__ == '__main__':
    main()

