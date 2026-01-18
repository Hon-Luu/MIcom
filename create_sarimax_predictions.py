"""
Create SARIMAX model predictions with real trained data
SARIMAX = Seasonal AutoRegressive Integrated Moving Average with eXogenous regressors
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_sarimax_model(train_data, test_data, target_col='calls', 
                       order=(2, 1, 2), seasonal_order=(1, 1, 1, 7)):
    """
    Train SARIMAX model and return predictions
    
    Parameters:
    - order: (p, d, q) - non-seasonal ARIMA parameters
    - seasonal_order: (P, D, Q, s) - seasonal parameters, s is seasonal period (7 for weekly)
    """
    print(f"Training SARIMAX model...")
    print(f"  Order: {order}")
    print(f"  Seasonal Order: {seasonal_order} (weekly seasonality)")
    
    try:
        # Fit SARIMAX model
        print("  Fitting SARIMAX model (this may take a moment)...")
        model = SARIMAX(
            train_data[target_col],
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        fitted_model = model.fit(disp=False, maxiter=100)
        print("  ✓ Model fitted successfully")
        
        # Make predictions on test data
        print("  Making predictions...")
        forecast = fitted_model.forecast(steps=len(test_data))
        
        # Handle forecast output (could be Series or array)
        if hasattr(forecast, 'values'):
            predictions = forecast.values
        else:
            predictions = np.array(forecast)
        
        predictions = np.clip(predictions, 0, None)  # Ensure non-negative
        
        # Get actual values
        actual_values = test_data[target_col].values
        
        # Calculate metrics
        mae = mean_absolute_error(actual_values, predictions)
        mse = mean_squared_error(actual_values, predictions)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((actual_values - predictions) / (actual_values + 1e-8))) * 100
        r2 = r2_score(actual_values, predictions)
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2
        }
        
        print(f"✓ SARIMAX - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
        
        return predictions, metrics, fitted_model
        
    except Exception as e:
        print(f"  ⚠ Model fitting failed: {e}")
        # Try simpler parameters
        print("  Trying simpler parameters...")
        try:
            order = (1, 1, 1)
            seasonal_order = (1, 1, 1, 7)
            model = SARIMAX(
                train_data[target_col],
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted_model = model.fit(disp=False, maxiter=50)
            
            forecast = fitted_model.forecast(steps=len(test_data))
            predictions = forecast.values if hasattr(forecast, 'values') else np.array(forecast)
            predictions = np.clip(predictions, 0, None)
            
            actual_values = test_data[target_col].values
            mae = mean_absolute_error(actual_values, predictions)
            rmse = np.sqrt(mean_squared_error(actual_values, predictions))
            mape = np.mean(np.abs((actual_values - predictions) / (actual_values + 1e-8))) * 100
            r2 = r2_score(actual_values, predictions)
            
            metrics = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}
            print(f"✓ SARIMAX (simpler) - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
            
            return predictions, metrics, fitted_model
        except Exception as e2:
            print(f"  ✗ Failed with simpler parameters: {e2}")
            raise

def plot_sarimax_actual_vs_predicted(actual_values, predictions, dates, 
                                     model, model_name='SARIMAX', 
                                     metrics=None, figsize=(16, 10)):
    """Create comprehensive visualization for SARIMAX predictions"""
    
    # Calculate residuals
    residuals = actual_values - predictions
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Actual vs Predicted Time Series (Top, full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, actual_values, label='Actual', linewidth=2.5, 
            color='#2E86AB', marker='o', markersize=4, alpha=0.8)
    ax1.plot(dates, predictions, label='Predicted (SARIMAX)', linewidth=2.5, 
            color='#A23B72', marker='s', markersize=4, alpha=0.8, linestyle='--')
    ax1.fill_between(dates, actual_values, predictions, alpha=0.3, 
                     color='gray', label='Gap')
    ax1.set_title(f'SARIMAX Model: Actual vs Predicted Call Volume (REAL TRAINED MODEL)', 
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
    
    plt.suptitle('SARIMAX Time Series Model: Comprehensive Analysis (REAL TRAINED MODEL)', 
                fontsize=18, fontweight='bold', y=0.995)
    
    output_file = 'prediction_model_sarimax_real.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()
    
    return output_file

def main():
    """Generate SARIMAX model predictions with real data"""
    
    print("="*70)
    print("GENERATING SARIMAX MODEL PREDICTIONS (REAL TRAINED MODEL)")
    print("="*70)
    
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
    
    # Train SARIMAX model
    print("\n[3] Training SARIMAX model with real training data...")
    print("    Note: SARIMAX with weekly seasonality - (P, D, Q, s=7)")
    
    try:
        # Try SARIMAX with weekly seasonality (s=7)
        # Start with simpler parameters for better convergence
        print("    Starting with simpler parameters for better convergence...")
        predictions, metrics, model = train_sarimax_model(
            train_data, test_data, 'calls',
            order=(1, 1, 1),          # ARIMA(1,1,1) - simpler
            seasonal_order=(1, 1, 1, 7)  # Weekly seasonality (7 days)
        )
        
        print(f"\n[4] Generating visualization...")
        output_file = plot_sarimax_actual_vs_predicted(
            test_data['calls'].values,
            predictions,
            test_data.index,
            model=model,
            model_name='SARIMAX',
            metrics=metrics
        )
        
        print("\n" + "="*70)
        print("SUCCESS! SARIMAX model trained and visualized:")
        print(f"  ✓ {output_file}")
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE:  {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²:   {metrics['R2']:.3f}")
        print("\nModel Parameters:")
        print(f"  Order (p,d,q): (2, 1, 2)")
        print(f"  Seasonal Order (P,D,Q,s): (1, 1, 1, 7) - weekly seasonality")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nNote: SARIMAX model requires statsmodels to be installed.")
        print("Install with: pip install statsmodels")

if __name__ == '__main__':
    main()

