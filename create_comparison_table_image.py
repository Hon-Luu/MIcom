"""
Create a visualization image of the model comparison table
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import Rectangle
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def create_comparison_table_image():
    """Create a visual comparison table image"""
    
    # Load the comparison table
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    df = pd.read_csv(f'{data_dir}/model_comparison_table.csv')
    
    # Sort by R² Score (best first)
    df = df.sort_values('R² Score', ascending=False).reset_index(drop=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')
    
    # Table dimensions
    n_rows = len(df) + 2  # +2 for header and note row
    n_cols = 7  # Model, R², RMSE, MAE, MAPE, Accuracy, Recommendation
    
    cell_height = 0.12
    cell_width = 0.135
    start_y = 0.85
    start_x = 0.05
    
    # Color scheme
    header_color = '#2E86AB'
    best_color = '#E8F4F8'
    good_color = '#F0F8F0'
    acceptable_color = '#FFF8E1'
    poor_color = '#FFEBEE'
    
    # Draw table cells
    y_pos = start_y
    
    # Header row
    headers = ['Model', 'R² Score', 'RMSE', 'MAE', 'MAPE\n(%)', 'Accuracy\nScore (%)', 'Recommendation']
    x_pos = start_x
    for i, header in enumerate(headers):
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1.5, edgecolor='black', facecolor=header_color)
        ax.add_patch(rect)
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, header,
               ha='center', va='center', fontsize=11, fontweight='bold', color='white')
        x_pos += cell_width
    
    y_pos -= cell_height
    
    # Data rows
    for idx, row in df.iterrows():
        x_pos = start_x
        
        # Determine row color based on performance
        r2 = row['R² Score']
        mape = row['MAPE (%)']
        
        if r2 > 0.85 and mape < 15:
            row_color = best_color
        elif r2 > 0.75 and mape < 20:
            row_color = good_color
        elif r2 > 0.5:
            row_color = acceptable_color
        else:
            row_color = poor_color
        
        # Model name
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, row['Model'],
               ha='center', va='center', fontsize=10, fontweight='bold')
        x_pos += cell_width
        
        # R² Score
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        r2_text = f"{row['R² Score']:.3f}"
        if idx == 0:  # Best R²
            r2_text += " 🏆"
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, r2_text,
               ha='center', va='center', fontsize=9.5)
        x_pos += cell_width
        
        # RMSE
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        rmse_text = f"{row['RMSE']:.2f}"
        if row['RMSE'] == df['RMSE'].min():
            rmse_text += " ✓"
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, rmse_text,
               ha='center', va='center', fontsize=9.5)
        x_pos += cell_width
        
        # MAE
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, f"{row['MAE']:.2f}",
               ha='center', va='center', fontsize=9.5)
        x_pos += cell_width
        
        # MAPE
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        mape_text = f"{row['MAPE (%)']:.2f}%"
        if row['MAPE (%)'] == df['MAPE (%)'].min():
            mape_text += " 🏆"
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, mape_text,
               ha='center', va='center', fontsize=9.5)
        x_pos += cell_width
        
        # Accuracy Score
        rect = Rectangle((x_pos, y_pos - cell_height), cell_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        acc_text = f"{row['Accuracy Score (%)']:.2f}%"
        if row['Accuracy Score (%)'] == df['Accuracy Score (%)'].max():
            acc_text += " 🏆"
        ax.text(x_pos + cell_width/2, y_pos - cell_height/2, acc_text,
               ha='center', va='center', fontsize=9.5)
        x_pos += cell_width
        
        # Recommendation (wider cell)
        rec_width = 0.30
        rect = Rectangle((x_pos, y_pos - cell_height), rec_width, cell_height,
                        linewidth=1, edgecolor='gray', facecolor=row_color)
        ax.add_patch(rect)
        
        # Wrap recommendation text
        rec = str(row['Recommendation'])
        if len(rec) > 50:
            # Split long recommendations
            parts = rec.split(' | ')
            rec = '\n'.join(parts[:2])  # Show first 2 parts
        ax.text(x_pos + rec_width/2, y_pos - cell_height/2, rec,
               ha='center', va='center', fontsize=8.5, wrap=True)
        
        y_pos -= cell_height
    
    # Add title
    plt.text(0.5, 0.95, 'Time Series Model Performance Comparison', 
            ha='center', va='top', fontsize=18, fontweight='bold',
            transform=fig.transFigure)
    
    # Add subtitle
    plt.text(0.5, 0.92, 'Call Center Volume Prediction Models', 
            ha='center', va='top', fontsize=14, style='italic',
            transform=fig.transFigure)
    
    # Add note about metrics
    note_text = "Note: ROC/AUC are classification metrics (not applicable). Using regression metrics: R² Score, RMSE, MAE, MAPE, Accuracy Score"
    plt.text(0.5, 0.02, note_text,
            ha='center', va='bottom', fontsize=9, style='italic', color='gray',
            transform=fig.transFigure, wrap=True)
    
    # Add legend/explanation
    legend_y = 0.08
    legend_text = """
🏆 = Best in category
✓ = Best RMSE (lowest error)
Colors: Blue=Excellent | Green=Good | Yellow=Acceptable | Red=Needs Improvement
"""
    plt.text(0.02, legend_y, legend_text,
            ha='left', va='bottom', fontsize=9,
            transform=fig.transFigure, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Add recommendation box
    best_model = df.iloc[0]
    rec_box = f"""
🎯 Production Recommendation:
   Model: {best_model['Model']}
   R²: {best_model['R² Score']:.3f}
   MAPE: {best_model['MAPE (%)']:.2f}%
   RMSE: {best_model['RMSE']:.2f}
"""
    plt.text(0.98, legend_y, rec_box,
            ha='right', va='bottom', fontsize=9, fontweight='bold',
            transform=fig.transFigure,
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    
    # Save figure
    output_file = f'{data_dir}/model_comparison_table.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Comparison table image saved: {output_file}")
    plt.close()
    
    return output_file

if __name__ == '__main__':
    create_comparison_table_image()

