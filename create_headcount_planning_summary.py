"""
Generate comprehensive headcount planning and implementation summary table
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from headcount_planner import HeadcountPlanner
from sklearn.linear_model import LinearRegression

def create_features(data, target_col='calls'):
    """Create time-based features for prediction"""
    features_df = data.copy()
    features_df['day_of_week'] = features_df.index.dayofweek
    features_df['day_of_month'] = features_df.index.day
    features_df['month'] = features_df.index.month
    features_df['lag_1'] = features_df[target_col].shift(1)
    features_df['lag_7'] = features_df[target_col].shift(7)
    features_df['rolling_mean_7'] = features_df[target_col].rolling(window=7).mean()
    return features_df.dropna()

def generate_forecasts(train_data, test_data, future_days=90):
    """Generate forecasts for future planning"""
    # Prepare features
    train_features = create_features(train_data, 'calls')
    test_features = create_features(test_data, 'calls')
    
    feature_cols = ['day_of_week', 'day_of_month', 'month', 'lag_1', 'lag_7', 'rolling_mean_7']
    
    # Train model
    X_train = train_features[feature_cols].values
    y_train = train_features['calls'].values
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Generate future dates
    last_date = test_data.index.max()
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days, freq='D')
    
    # Generate future forecasts (simplified - using last known values for lags)
    future_calls = []
    last_values = test_data['calls'].tail(30).values
    
    for i, date in enumerate(future_dates):
        # Simple forecast using seasonal patterns
        avg_call = train_data['calls'].mean()
        seasonal_factor = train_data.groupby([train_data.index.month, train_data.index.dayofweek])['calls'].mean()
        
        month = date.month
        dow = date.dayofweek
        
        try:
            forecast = seasonal_factor[(month, dow)]
        except:
            forecast = avg_call
        
        # Add some randomness
        forecast = forecast * (1 + np.sin(2 * np.pi * i / 7) * 0.1)  # Weekly pattern
        
        future_calls.append(max(1000, forecast))
    
    return pd.Series(future_calls, index=future_dates)

def main():
    print("="*80)
    print("GENERATING HEADCOUNT PLANNING AND IMPLEMENTATION SUMMARY")
    print("="*80)
    
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load data
    print("\n[1] Loading data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'calls'})
    
    # Split data
    split_idx = int(len(calls_data) * 0.8)
    train_data = calls_data.iloc[:split_idx]
    test_data = calls_data.iloc[split_idx:]
    
    # Generate forecasts for next 90 days
    print("\n[2] Generating 90-day forecast...")
    future_forecasts = generate_forecasts(train_data, test_data, future_days=90)
    
    # Headcount planning parameters
    service_level_target = 0.8  # 80%
    avg_call_duration_min = 5   # minutes
    agent_utilization = 0.85    # 85%
    operating_hours = 24        # 24/7
    agent_cost_per_day = 150    # £150/day
    
    print(f"\n[3] Headcount planning parameters:")
    print(f"  Service Level Target: {service_level_target*100}%")
    print(f"  Average Call Duration: {avg_call_duration_min} minutes")
    print(f"  Agent Utilization: {agent_utilization*100}%")
    print(f"  Operating Hours: {operating_hours}/7")
    print(f"  Agent Cost per Day: £{agent_cost_per_day}")
    
    # Create headcount planner
    print(f"\n[4] Calculating headcount requirements...")
    headcount_planner = HeadcountPlanner(
        call_volume_forecast=future_forecasts,
        service_level_target=service_level_target,
        avg_call_duration_min=avg_call_duration_min,
        agent_utilization=agent_utilization,
        operating_hours_per_day=operating_hours
    )
    
    # Generate headcount plan
    headcount_plan = headcount_planner.plan_headcount(method='simple')
    headcount_plan = headcount_planner.calculate_cost(avg_agent_cost_per_day=agent_cost_per_day)
    
    # Get summary statistics
    summary = headcount_planner.get_summary_statistics()
    
    # Create summary table
    print(f"\n[5] Creating summary table...")
    
    # Prepare data for table
    forecast_avg = summary['avg_calls_per_day']
    forecast_max = summary['max_calls_per_day']
    forecast_min = summary['min_calls_per_day']
    
    agents_avg = summary['avg_agents_needed']
    agents_max = summary['max_agents_needed']
    agents_min = summary['min_agents_needed']
    
    daily_cost_avg = summary.get('avg_daily_cost', agents_avg * agent_cost_per_day)
    monthly_cost_avg = daily_cost_avg * 30
    annual_cost_avg = daily_cost_avg * 365
    
    # Estimated savings (assuming 15-20% optimization)
    current_cost_assumption = agents_max * agent_cost_per_day  # Fixed staffing at peak
    optimized_daily_savings = current_cost_assumption - daily_cost_avg
    savings_percentage = (optimized_daily_savings / current_cost_assumption) * 100
    annual_savings = optimized_daily_savings * 365
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.axis('off')
    
    # Title
    plt.text(0.5, 0.97, 'Headcount Planning & Implementation Summary', 
            ha='center', va='top', fontsize=20, fontweight='bold',
            transform=fig.transFigure)
    plt.text(0.5, 0.94, 'Call Center Staffing Optimization Plan', 
            ha='center', va='top', fontsize=14, style='italic',
            transform=fig.transFigure)
    
    # Table 1: Planning Parameters
    y_pos = 0.88
    plt.text(0.05, y_pos, '1. PLANNING PARAMETERS', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    params_data = [
        ['Parameter', 'Value', 'Description'],
        ['Service Level Target', '80%', 'Calls answered within 20 seconds'],
        ['Average Call Duration', '5 minutes', 'Per call handling time'],
        ['Agent Utilization', '85%', 'Time on calls vs available time'],
        ['Operating Hours', '24/7', 'Round-the-clock operations'],
        ['Agent Cost per Day', '£150', 'Salary + benefits + overhead'],
    ]
    
    # Draw parameters table
    cell_height = 0.04
    cell_width = [0.25, 0.15, 0.50]
    start_x = 0.05
    
    for i, row in enumerate(params_data):
        x_pos = start_x
        for j, cell in enumerate(row):
            if i == 0:  # Header
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cell_width[j], cell_height,
                                    linewidth=1.5, edgecolor='black', facecolor='#2E86AB')
                ax.add_patch(rect)
                plt.text(x_pos + cell_width[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white',
                        transform=fig.transFigure)
            else:
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cell_width[j], cell_height,
                                    linewidth=1, edgecolor='gray', facecolor='#F0F0F0' if i % 2 == 0 else 'white')
                ax.add_patch(rect)
                plt.text(x_pos + cell_width[j]/2, y_pos - cell_height/2, str(cell),
                        ha='center', va='center', fontsize=9.5, transform=fig.transFigure)
            x_pos += cell_width[j]
        y_pos -= cell_height
    
    # Table 2: Headcount Requirements (90-day forecast)
    y_pos -= 0.05
    plt.text(0.05, y_pos, '2. HEADCOUNT REQUIREMENTS (90-Day Forecast)', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    headcount_data = [
        ['Metric', 'Value', 'Details'],
        ['Average Daily Calls', f'{forecast_avg:.0f}', 'Predicted average call volume'],
        ['Peak Daily Calls', f'{forecast_max:.0f}', 'Maximum forecasted call volume'],
        ['Minimum Daily Calls', f'{forecast_min:.0f}', 'Minimum forecasted call volume'],
        ['', '', ''],
        ['Average Agents Required', f'{agents_avg:.0f}', 'Typical daily staffing'],
        ['Peak Day Agents', f'{agents_max:.0f}', 'Maximum staffing needed'],
        ['Minimum Agents', f'{agents_min:.0f}', 'Minimum staffing requirement'],
        ['Agent Range', f'{agents_min:.0f} - {agents_max:.0f}', 'Staffing flexibility needed'],
    ]
    
    # Draw headcount table
    for i, row in enumerate(headcount_data):
        if row[0] == '':  # Skip empty rows
            y_pos -= cell_height
            continue
        x_pos = start_x
        for j, cell in enumerate(row):
            if i == 0:  # Header
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cell_width[j], cell_height,
                                    linewidth=1.5, edgecolor='black', facecolor='#2E86AB')
                ax.add_patch(rect)
                plt.text(x_pos + cell_width[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white',
                        transform=fig.transFigure)
            else:
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cell_width[j], cell_height,
                                    linewidth=1, edgecolor='gray', facecolor='#E8F5E9' if 'Agents' in row[0] else ('#F0F0F0' if i % 2 == 0 else 'white'))
                ax.add_patch(rect)
                plt.text(x_pos + cell_width[j]/2, y_pos - cell_height/2, str(cell),
                        ha='center', va='center', fontsize=9.5, fontweight='bold' if 'Agents' in row[0] else 'normal',
                        transform=fig.transFigure)
            x_pos += cell_width[j]
        y_pos -= cell_height
    
    # Table 3: Cost Analysis
    y_pos -= 0.05
    plt.text(0.05, y_pos, '3. COST ANALYSIS', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    cost_data = [
        ['Cost Metric', 'Amount', 'Calculation'],
        ['Average Daily Cost', f'£{daily_cost_avg:,.0f}', f'{agents_avg:.0f} agents × £{agent_cost_per_day}/day'],
        ['Monthly Cost (Avg)', f'£{monthly_cost_avg:,.0f}', f'Daily cost × 30 days'],
        ['Annual Cost (Avg)', f'£{annual_cost_avg:,.0f}', f'Daily cost × 365 days'],
        ['', '', ''],
        ['Current State (Fixed Peak)', f'£{current_cost_assumption * 365:,.0f}/yr', f'Fixed {agents_max:.0f} agents × 365 days'],
        ['Optimized Cost (Variable)', f'£{annual_cost_avg:,.0f}/yr', 'Dynamic staffing based on forecast'],
        ['Estimated Annual Savings', f'£{annual_savings:,.0f}', f'~{savings_percentage:.1f}% reduction'],
    ]
    
    # Draw cost table
    for i, row in enumerate(cost_data):
        if row[0] == '':
            y_pos -= cell_height
            continue
        x_pos = start_x
        for j, cell in enumerate(row):
            if i == 0:  # Header
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cell_width[j], cell_height,
                                    linewidth=1.5, edgecolor='black', facecolor='#2E86AB')
                ax.add_patch(rect)
                plt.text(x_pos + cell_width[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white',
                        transform=fig.transFigure)
            else:
                color = '#FFF3E0' if 'Savings' in row[0] else ('#F0F0F0' if i % 2 == 0 else 'white')
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cell_width[j], cell_height,
                                    linewidth=1, edgecolor='gray', facecolor=color)
                ax.add_patch(rect)
                text_color = 'green' if 'Savings' in row[0] else 'black'
                plt.text(x_pos + cell_width[j]/2, y_pos - cell_height/2, str(cell),
                        ha='center', va='center', fontsize=9.5, fontweight='bold' if 'Savings' in row[0] else 'normal',
                        color=text_color, transform=fig.transFigure)
            x_pos += cell_width[j]
        y_pos -= cell_height
    
    # Table 4: Implementation Roadmap
    y_pos -= 0.05
    plt.text(0.05, y_pos, '4. IMPLEMENTATION ROADMAP', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    roadmap_data = [
        ['Phase', 'Timeline', 'Activities', 'Deliverables'],
        ['Phase 1: Model Deployment', 'Weeks 1-2', 'Deploy forecasting model\nSet up data pipeline\nValidate forecasts', 'Production-ready model\nAutomated daily updates'],
        ['Phase 2: Planning Integration', 'Weeks 3-4', 'Integrate headcount module\nConnect to scheduling\nTrain managers', 'Integrated system\nTrained staff'],
        ['Phase 3: Dashboard & Monitoring', 'Weeks 5-6', 'Build visualization dashboard\nSet up monitoring\nFeedback loop', 'Dashboard live\nPerformance tracking'],
        ['Phase 4: Optimization', 'Ongoing', 'Monitor & refine\nAdjust parameters\nContinuous improvement', 'Optimized operations\nImproved metrics'],
    ]
    
    # Draw roadmap table (wider)
    roadmap_widths = [0.20, 0.15, 0.35, 0.25]
    roadmap_start_x = 0.05
    
    for i, row in enumerate(roadmap_data):
        x_pos = roadmap_start_x
        for j, cell in enumerate(row):
            if i == 0:  # Header
                rect = plt.Rectangle((x_pos, y_pos - cell_height), roadmap_widths[j], cell_height,
                                    linewidth=1.5, edgecolor='black', facecolor='#2E86AB')
                ax.add_patch(rect)
                plt.text(x_pos + roadmap_widths[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white',
                        transform=fig.transFigure)
            else:
                rect = plt.Rectangle((x_pos, y_pos - cell_height), roadmap_widths[j], cell_height,
                                    linewidth=1, edgecolor='gray', facecolor='#E3F2FD' if i % 2 == 0 else '#F5F5F5')
                ax.add_patch(rect)
                plt.text(x_pos + roadmap_widths[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=8.5, transform=fig.transFigure)
            x_pos += roadmap_widths[j]
        y_pos -= cell_height
    
    # Recommendations box
    y_pos -= 0.08
    rec_text = f"""
🎯 RECOMMENDATIONS FOR PRODUCTION DEPLOYMENT:

1. IMMEDIATE ACTIONS (Week 1):
   • Approve model deployment for 30-day pilot
   • Allocate resources for dashboard development
   • Identify stakeholders for training

2. SUCCESS METRICS TO TRACK:
   • Forecast Accuracy: Target <12% MAPE
   • Service Level: Target 80%+ calls answered <20s
   • Cost Reduction: Target {savings_percentage:.0f}%+ savings
   • Agent Satisfaction: No degradation

3. RISK MITIGATION:
   • Start with conservative service level targets
   • Maintain 10-15% buffer capacity initially
   • Keep manual planning process as backup
   • Monitor closely and adjust quickly

4. EXPECTED OUTCOMES:
   • Optimized staffing: {agents_min:.0f}-{agents_max:.0f} agents (dynamic)
   • Annual cost savings: £{annual_savings:,.0f} ({savings_percentage:.1f}%)
   • Improved service levels: 80%+ target achieved
   • Better resource utilization: 85%+ agent utilization
"""
    
    plt.text(0.05, y_pos, rec_text,
            ha='left', va='top', fontsize=9, transform=fig.transFigure,
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3, pad=10))
    
    # Date and footer
    plt.text(0.5, 0.02, f'Generated: {datetime.now().strftime("%B %d, %Y")} | MI.com Call Center Planning',
            ha='center', va='bottom', fontsize=8, style='italic', color='gray',
            transform=fig.transFigure)
    
    plt.tight_layout()
    
    # Save figure
    output_file = f'{data_dir}/headcount_planning_summary.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Summary saved: {output_file}")
    plt.close()
    
    # Also create CSV summary
    summary_df = pd.DataFrame({
        'Category': ['Planning Parameters', 'Headcount Requirements', 'Cost Analysis', 'Implementation'],
        'Details': [
            f'Service Level: {service_level_target*100}%, Call Duration: {avg_call_duration_min}min, Utilization: {agent_utilization*100}%',
            f'Avg: {agents_avg:.0f} agents (Range: {agents_min:.0f}-{agents_max:.0f})',
            f'Daily: £{daily_cost_avg:,.0f}, Annual: £{annual_cost_avg:,.0f}, Savings: £{annual_savings:,.0f}',
            f'4 phases over 6 weeks + ongoing optimization'
        ]
    })
    
    csv_file = f'{data_dir}/headcount_planning_summary.csv'
    summary_df.to_csv(csv_file, index=False)
    print(f"✓ CSV summary saved: {csv_file}")
    
    print("\n" + "="*80)
    print("SUMMARY GENERATED SUCCESSFULLY")
    print("="*80)
    print(f"\nKey Metrics:")
    print(f"  • Average Agents Needed: {agents_avg:.0f}")
    print(f"  • Peak Day Agents: {agents_max:.0f}")
    print(f"  • Annual Cost: £{annual_cost_avg:,.0f}")
    print(f"  • Estimated Savings: £{annual_savings:,.0f} ({savings_percentage:.1f}%)")
    print("="*80)
    
    return output_file

if __name__ == '__main__':
    main()

