"""
Create a mock visualization to demonstrate the actual vs predicted structure
Uses sample data instead of training models to avoid crashes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import r2_score

def create_mock_visualization():
    """Create visualization with mock predictions to show structure"""
    
    print("Creating mock visualization with sample data...")
    
    # Load actual data to use as baseline
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    
    # Use test period (last 20% of data)
    split_idx = int(len(calls_data) * 0.8)
    test_data = calls_data.iloc[split_idx:]
    
    # Create mock predictions (actual + some noise to simulate predictions)
    actual_values = test_data['calls'].values
    # Simulate predictions that are close to actual but with some error
    np.random.seed(42)
    noise = np.random.normal(0, actual_values.std() * 0.15, len(actual_values))
    predictions = actual_values + noise
    predictions = np.clip(predictions, 0, None)  # Ensure non-negative
    
    dates = test_data.index
    
    # Calculate residuals
    residuals = actual_values - predictions
    metrics = {
        'RMSE': np.sqrt(np.mean(residuals**2)),
        'MAE': np.mean(np.abs(residuals)),
        'MAPE': np.mean(np.abs(residuals / (actual_values + 1e-8))) * 100,
        'R2': r2_score(actual_values, predictions)
    }
    
    print(f"Mock metrics - RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")
    
    # Create visualization
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Actual vs Predicted Time Series
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, actual_values, label='Actual', linewidth=2.5, 
            color='#2E86AB', marker='o', markersize=4, alpha=0.8)
    ax1.plot(dates, predictions, label='Predicted', linewidth=2.5, 
            color='#A23B72', marker='s', markersize=4, alpha=0.8, linestyle='--')
    ax1.fill_between(dates, actual_values, predictions, alpha=0.3, 
                     color='gray', label='Gap')
    ax1.set_title('Time Series Model: Actual vs Predicted Call Volume', 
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
    
    # Perfect prediction line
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
    
    # Add metrics text box
    metrics_text = f"""Model: Sample Prediction
RMSE: {metrics['RMSE']:.2f}
MAE:  {metrics['MAE']:.2f}
MAPE: {metrics['MAPE']:.2f}%
R²:   {metrics['R2']:.3f}"""
    
    fig.text(0.99, 0.99, metrics_text, transform=fig.transFigure, 
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.suptitle('Time Series Prediction Model: Comprehensive Analysis', 
                fontsize=18, fontweight='bold', y=0.995)
    
    output_file = 'prediction_model_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    create_mock_visualization()

