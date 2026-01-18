"""
Generate visualization images showing actual vs predicted and gap/residuals
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import r2_score

from time_series_modeling import TimeSeriesAnalyzer, TimeSeriesPredictor

def plot_actual_vs_predicted_with_gap(predictor, model_name='ARIMA', figsize=(16, 10)):
    """
    Create comprehensive visualization showing:
    1. Actual vs Predicted time series
    2. Gap/Residuals plot
    3. Actual vs Predicted scatter plot
    """
    
    if model_name not in predictor.predictions:
        print(f"Model {model_name} not found in predictions. Available: {list(predictor.predictions.keys())}")
        # Use first available model
        model_name = list(predictor.predictions.keys())[0]
        print(f"Using {model_name} instead.")
    
    predictions = predictor.predictions[model_name]
    actual_values = predictor.test_data[predictor.target_col].values[:len(predictions)]
    dates = predictor.test_data.index[:len(predictions)]
    
    # Calculate residuals/gap
    residuals = actual_values - predictions
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Actual vs Predicted Time Series (Top, full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, actual_values, label='Actual', linewidth=2.5, color='#2E86AB', marker='o', markersize=4, alpha=0.8)
    ax1.plot(dates, predictions, label='Predicted', linewidth=2.5, color='#A23B72', marker='s', markersize=4, alpha=0.8, linestyle='--')
    ax1.fill_between(dates, actual_values, predictions, alpha=0.3, color='gray', label='Gap')
    ax1.set_title(f'{model_name} Model: Actual vs Predicted Call Volume', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Call Volume', fontsize=12)
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Residuals/Gap Plot (Middle Left)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(dates, residuals, linewidth=2, color='#F18F01', marker='o', markersize=4, alpha=0.8)
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.fill_between(dates, 0, residuals, alpha=0.3, color='red', where=(residuals > 0), label='Over-predicted')
    ax2.fill_between(dates, 0, residuals, alpha=0.3, color='green', where=(residuals < 0), label='Under-predicted')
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
    ax3.axvline(x=np.mean(residuals), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {np.mean(residuals):.1f}')
    ax3.set_title('Residuals Distribution', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Residual Value', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # Plot 4: Actual vs Predicted Scatter (Bottom Left)
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.scatter(actual_values, predictions, alpha=0.6, s=50, color='#2E86AB', edgecolors='black', linewidths=0.5)
    
    # Perfect prediction line (y=x)
    min_val = min(actual_values.min(), predictions.min())
    max_val = max(actual_values.max(), predictions.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction', alpha=0.8)
    
    ax4.set_title('Actual vs Predicted Scatter', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Actual Call Volume', fontsize=11)
    ax4.set_ylabel('Predicted Call Volume', fontsize=11)
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    # Calculate and display R²
    r2 = r2_score(actual_values, predictions)
    ax4.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax4.transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 5: Residuals Over Time (Percentage) (Bottom Right)
    ax5 = fig.add_subplot(gs[2, 1])
    percentage_error = (residuals / (actual_values + 1e-8)) * 100
    ax5.plot(dates, percentage_error, linewidth=2, color='#A23B72', marker='o', markersize=4, alpha=0.8)
    ax5.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax5.set_title('Prediction Error (% of Actual)', fontsize=14, fontweight='bold')
    ax5.set_ylabel('Error (%)', fontsize=11)
    ax5.set_xlabel('Date', fontsize=11)
    ax5.grid(True, alpha=0.3, linestyle='--')
    ax5.tick_params(axis='x', rotation=45)
    
    # Add metrics text box
    metrics_text = f"""Model: {model_name}
RMSE: {predictor.metrics[model_name]['RMSE']:.2f}
MAE:  {predictor.metrics[model_name]['MAE']:.2f}
MAPE: {predictor.metrics[model_name]['MAPE']:.2f}%"""
    
    fig.text(0.99, 0.99, metrics_text, transform=fig.transFigure, 
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.suptitle('Time Series Prediction Model: Comprehensive Analysis', 
                fontsize=18, fontweight='bold', y=0.995)
    
    output_file = f'prediction_model_{model_name.lower()}_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()
    
    return fig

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
    
    # Create predictor
    calls_predictor = TimeSeriesPredictor(calls_train, calls_test, 'value')
    
    # Train ARIMA model (most reliable, no external dependencies)
    print("\n[2] Training ARIMA model...")
    try:
        calls_predictor.arima_model(order=(5, 1, 0))
        print("✓ ARIMA model trained successfully")
    except Exception as e:
        print(f"⚠ ARIMA failed: {e}")
    
    # Train Prophet model
    print("\n[3] Training Prophet model...")
    try:
        calls_predictor.prophet_model()
        print("✓ Prophet model trained successfully")
    except Exception as e:
        print(f"⚠ Prophet failed: {e}")
    
    # Generate visualizations for each model
    print("\n[4] Generating visualizations...")
    
    available_models = list(calls_predictor.predictions.keys())
    print(f"✓ Available models: {available_models}")
    
    for model_name in available_models:
        print(f"\n  Creating visualization for {model_name}...")
        plot_actual_vs_predicted_with_gap(calls_predictor, model_name=model_name)
    
    print("\n" + "="*70)
    print("VISUALIZATION GENERATION COMPLETE!")
    print("="*70)
    print(f"\nGenerated {len(available_models)} visualization file(s)")
    print("Files saved in current directory:")
    for model_name in available_models:
        print(f"  - prediction_model_{model_name.lower()}_analysis.png")

if __name__ == '__main__':
    main()

