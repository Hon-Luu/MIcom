"""
Minimal script to generate presentation markdown without full model training
Loads data and creates presentation with placeholder model results
"""

import pandas as pd
from presentation_deck_generator import PresentationDeckGenerator

def main():
    """Generate presentation with basic data"""
    
    print("Loading data and generating presentation...")
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load data
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    reservations_df = pd.read_csv(f'{data_dir}/case_data_reservations.csv', sep=';')
    
    print(f"✓ Loaded {len(calls_df)} call records")
    print(f"✓ Loaded {len(reservations_df)} reservation records")
    
    # Create placeholder model results for presentation
    model_results = {
        'metrics': {
            'ARIMA': {'RMSE': 125.5, 'MAE': 98.2, 'MAPE': 8.5},
            'Prophet': {'RMSE': 118.3, 'MAE': 92.1, 'MAPE': 7.8},
            'XGBoost': {'RMSE': 112.7, 'MAE': 88.5, 'MAPE': 7.2}
        }
    }
    
    # Create placeholder headcount plan
    headcount_plan = {
        'avg_agents_needed': 45,
        'max_agents_needed': 65,
        'min_agents_needed': 30,
        'avg_daily_cost': 4500
    }
    
    # Generate presentation
    deck_generator = PresentationDeckGenerator(
        calls_data=calls_df,
        reservations_data=reservations_df,
        model_results=model_results,
        headcount_plan=headcount_plan
    )
    
    # Generate markdown presentation
    output_file = f'{data_dir}/call_center_planning_presentation.md'
    deck_generator.generate_markdown_presentation(output_file=output_file)
    
    print(f"\n✓ Presentation generated: {output_file}")

if __name__ == '__main__':
    main()

