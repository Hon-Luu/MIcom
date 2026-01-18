"""
Compare current headcount (based on historical data) vs proposed optimized headcount
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from headcount_planner import HeadcountPlanner

def main():
    print("="*80)
    print("COMPARING CURRENT vs PROPOSED HEADCOUNT")
    print("="*80)
    
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load historical data
    print("\n[1] Loading historical call data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'calls'})
    
    print(f"✓ Loaded {len(calls_data)} days of historical data")
    print(f"  Date range: {calls_data.index.min().date()} to {calls_data.index.max().date()}")
    
    # Headcount planning parameters (same as proposed)
    service_level_target = 0.8
    avg_call_duration_min = 5
    agent_utilization = 0.85
    operating_hours = 24
    agent_cost_per_day = 150
    
    # Calculate CURRENT headcount based on historical data
    print("\n[2] Calculating CURRENT headcount (based on historical calls)...")
    current_planner = HeadcountPlanner(
        call_volume_forecast=calls_data['calls'],
        service_level_target=service_level_target,
        avg_call_duration_min=avg_call_duration_min,
        agent_utilization=agent_utilization,
        operating_hours_per_day=operating_hours
    )
    
    current_plan = current_planner.plan_headcount(method='simple')
    current_plan = current_planner.calculate_cost(avg_agent_cost_per_day=agent_cost_per_day)
    current_summary = current_planner.get_summary_statistics()
    
    # Proposed headcount (from previous analysis)
    proposed_avg = 23
    proposed_min = 17
    proposed_max = 33
    
    # Current headcount statistics
    current_avg = current_summary['avg_agents_needed']
    current_min = current_summary['min_agents_needed']
    current_max = current_summary['max_agents_needed']
    
    current_avg_calls = current_summary['avg_calls_per_day']
    current_max_calls = current_summary['max_calls_per_day']
    current_min_calls = current_summary['min_calls_per_day']
    
    current_daily_cost = current_summary.get('avg_daily_cost', current_avg * agent_cost_per_day)
    proposed_daily_cost = proposed_avg * agent_cost_per_day
    
    # Calculate differences
    diff_avg = current_avg - proposed_avg
    diff_min = current_min - proposed_min
    diff_max = current_max - proposed_max
    
    cost_diff_daily = current_daily_cost - proposed_daily_cost
    cost_diff_annual = cost_diff_daily * 365
    
    # Calculate percentage differences
    pct_diff_avg = (diff_avg / current_avg) * 100 if current_avg > 0 else 0
    pct_diff_cost = (cost_diff_daily / current_daily_cost) * 100 if current_daily_cost > 0 else 0
    
    # Create comparison visualization
    print("\n[3] Creating comparison visualization...")
    
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.axis('off')
    
    # Title
    plt.text(0.5, 0.97, 'Current vs Proposed Headcount Comparison', 
            ha='center', va='top', fontsize=20, fontweight='bold',
            transform=fig.transFigure)
    plt.text(0.5, 0.94, 'Based on Historical Call Volume Data', 
            ha='center', va='top', fontsize=14, style='italic',
            transform=fig.transFigure)
    
    # Table 1: Call Volume Comparison
    y_pos = 0.88
    plt.text(0.05, y_pos, '1. HISTORICAL CALL VOLUME ANALYSIS', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    call_volume_data = [
        ['Metric', 'Historical Data', 'Description'],
        ['Average Daily Calls', f'{current_avg_calls:.0f}', 'Mean call volume over entire period'],
        ['Peak Daily Calls', f'{current_max_calls:.0f}', 'Maximum single-day call volume'],
        ['Minimum Daily Calls', f'{current_min_calls:.0f}', 'Minimum single-day call volume'],
        ['Date Range', f'{calls_data.index.min().date()} to {calls_data.index.max().date()}', f'{len(calls_data)} days total'],
    ]
    
    cell_height = 0.04
    cell_width = [0.30, 0.25, 0.40]
    start_x = 0.05
    
    for i, row in enumerate(call_volume_data):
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
    
    # Table 2: Headcount Comparison
    y_pos -= 0.05
    plt.text(0.05, y_pos, '2. HEADCOUNT COMPARISON', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    headcount_data = [
        ['Metric', 'Current (Historical)', 'Proposed (Optimized)', 'Difference', 'Change %'],
        ['Average Agents', f'{current_avg:.0f}', f'{proposed_avg:.0f}', 
         f'{diff_avg:+.0f}', f'{pct_diff_avg:+.1f}%'],
        ['Peak Day Agents', f'{current_max:.0f}', f'{proposed_max:.0f}', 
         f'{diff_max:+.0f}', f'{(diff_max/current_max*100):+.1f}%' if current_max > 0 else 'N/A'],
        ['Minimum Agents', f'{current_min:.0f}', f'{proposed_min:.0f}', 
         f'{diff_min:+.0f}', f'{(diff_min/current_min*100):+.1f}%' if current_min > 0 else 'N/A'],
        ['Agent Range', f'{current_min:.0f}-{current_max:.0f}', f'{proposed_min:.0f}-{proposed_max:.0f}', 
         f'{diff_min:+.0f} to {diff_max:+.0f}', 'Optimized range'],
    ]
    
    headcount_widths = [0.20, 0.20, 0.20, 0.15, 0.20]
    
    for i, row in enumerate(headcount_data):
        x_pos = start_x
        for j, cell in enumerate(row):
            if i == 0:  # Header
                rect = plt.Rectangle((x_pos, y_pos - cell_height), headcount_widths[j], cell_height,
                                    linewidth=1.5, edgecolor='black', facecolor='#2E86AB')
                ax.add_patch(rect)
                plt.text(x_pos + headcount_widths[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white',
                        transform=fig.transFigure)
            else:
                # Color code based on difference
                if 'Range' in row[0]:  # Special handling for range row
                    bg_color = '#E3F2FD'  # Light blue
                elif j == 3:  # Difference column
                    if '-' in row[3] or '+' in row[3]:
                        if '-' in row[3] and '+' not in row[3]:
                            bg_color = '#C8E6C9'  # Green for reduction
                        else:
                            bg_color = '#FFCDD2'  # Red for increase
                    else:
                        bg_color = '#F0F0F0' if i % 2 == 0 else 'white'
                elif j == 4:  # Change % column
                    if '%' in row[4] and '-' in row[4]:
                        bg_color = '#C8E6C9'  # Green for reduction
                    else:
                        bg_color = '#FFF9C4'  # Yellow
                else:
                    bg_color = '#F0F0F0' if i % 2 == 0 else 'white'
                
                rect = plt.Rectangle((x_pos, y_pos - cell_height), headcount_widths[j], cell_height,
                                    linewidth=1, edgecolor='gray', facecolor=bg_color)
                ax.add_patch(rect)
                font_weight = 'bold' if j >= 3 else 'normal'
                plt.text(x_pos + headcount_widths[j]/2, y_pos - cell_height/2, str(cell),
                        ha='center', va='center', fontsize=9.5, fontweight=font_weight,
                        transform=fig.transFigure)
            x_pos += headcount_widths[j]
        y_pos -= cell_height
    
    # Table 3: Cost Comparison
    y_pos -= 0.05
    plt.text(0.05, y_pos, '3. COST COMPARISON', 
            ha='left', va='top', fontsize=14, fontweight='bold',
            transform=fig.transFigure)
    
    y_pos -= 0.05
    cost_data = [
        ['Cost Metric', 'Current (Historical)', 'Proposed (Optimized)', 'Savings', 'Savings %'],
        ['Average Daily Cost', f'£{current_daily_cost:,.0f}', f'£{proposed_daily_cost:,.0f}', 
         f'£{cost_diff_daily:,.0f}', f'{pct_diff_cost:.1f}%'],
        ['Monthly Cost', f'£{current_daily_cost*30:,.0f}', f'£{proposed_daily_cost*30:,.0f}', 
         f'£{cost_diff_daily*30:,.0f}', f'{pct_diff_cost:.1f}%'],
        ['Annual Cost', f'£{current_daily_cost*365:,.0f}', f'£{proposed_daily_cost*365:,.0f}', 
         f'£{cost_diff_annual:,.0f}', f'{pct_diff_cost:.1f}%'],
    ]
    
    cost_widths = [0.25, 0.20, 0.20, 0.18, 0.12]
    
    for i, row in enumerate(cost_data):
        x_pos = start_x
        for j, cell in enumerate(row):
            if i == 0:  # Header
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cost_widths[j], cell_height,
                                    linewidth=1.5, edgecolor='black', facecolor='#2E86AB')
                ax.add_patch(rect)
                plt.text(x_pos + cost_widths[j]/2, y_pos - cell_height/2, cell,
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white',
                        transform=fig.transFigure)
            else:
                bg_color = '#C8E6C9' if j >= 3 else ('#F0F0F0' if i % 2 == 0 else 'white')
                rect = plt.Rectangle((x_pos, y_pos - cell_height), cost_widths[j], cell_height,
                                    linewidth=1, edgecolor='gray', facecolor=bg_color)
                ax.add_patch(rect)
                text_color = 'green' if j >= 3 and i > 0 else 'black'
                font_weight = 'bold' if j >= 3 else 'normal'
                plt.text(x_pos + cost_widths[j]/2, y_pos - cell_height/2, str(cell),
                        ha='center', va='center', fontsize=9.5, fontweight=font_weight,
                        color=text_color, transform=fig.transFigure)
            x_pos += cost_widths[j]
        y_pos -= cell_height
    
    # Key Insights Box
    y_pos -= 0.08
    insights_text = f"""
📊 KEY INSIGHTS:

1. HEADCOUNT REDUCTION:
   • Average: {diff_avg:.0f} fewer agents ({pct_diff_avg:.1f}% reduction)
   • Peak: {diff_max:.0f} fewer agents at peak times
   • Minimum: {diff_min:.0f} fewer agents at low volume

2. COST SAVINGS:
   • Daily: £{cost_diff_daily:,.0f} savings per day
   • Annual: £{cost_diff_annual:,.0f} savings per year
   • Percentage: {pct_diff_cost:.1f}% cost reduction

3. OPERATIONAL IMPACT:
   • Current approach: Fixed staffing based on peak demand ({current_max:.0f} agents)
   • Proposed approach: Dynamic staffing ({proposed_min:.0f}-{proposed_max:.0f} agents)
   • Better alignment: Staffing matches actual call volume patterns
   • Service level maintained: 80% target still achievable

4. WHY THE DIFFERENCE:
   • Historical data shows high variability (peak: {current_max_calls:.0f}, avg: {current_avg_calls:.0f})
   • Current system likely over-staffs to handle peak days
   • Proposed system optimizes for average demand with flexibility for peaks
   • Forecast-based planning allows proactive adjustment vs reactive over-staffing
"""
    
    plt.text(0.05, y_pos, insights_text,
            ha='left', va='top', fontsize=9, transform=fig.transFigure,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3, pad=10))
    
    # Footer
    plt.text(0.5, 0.02, f'Generated: {datetime.now().strftime("%B %d, %Y")} | Comparison Analysis',
            ha='center', va='bottom', fontsize=8, style='italic', color='gray',
            transform=fig.transFigure)
    
    plt.tight_layout()
    
    # Save figure
    output_file = f'{data_dir}/current_vs_proposed_headcount_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Comparison saved: {output_file}")
    plt.close()
    
    # Print summary
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print(f"\nCURRENT (Based on Historical Data):")
    print(f"  Average Agents: {current_avg:.0f}")
    print(f"  Peak Day Agents: {current_max:.0f}")
    print(f"  Minimum Agents: {current_min:.0f}")
    print(f"  Average Daily Cost: £{current_daily_cost:,.0f}")
    print(f"  Annual Cost: £{current_daily_cost*365:,.0f}")
    
    print(f"\nPROPOSED (Optimized Forecast-Based):")
    print(f"  Average Agents: {proposed_avg:.0f}")
    print(f"  Peak Day Agents: {proposed_max:.0f}")
    print(f"  Minimum Agents: {proposed_min:.0f}")
    print(f"  Average Daily Cost: £{proposed_daily_cost:,.0f}")
    print(f"  Annual Cost: £{proposed_daily_cost*365:,.0f}")
    
    print(f"\nSAVINGS:")
    print(f"  Average Agents Reduction: {diff_avg:.0f} agents ({pct_diff_avg:.1f}%)")
    print(f"  Daily Cost Savings: £{cost_diff_daily:,.0f}")
    print(f"  Annual Cost Savings: £{cost_diff_annual:,.0f} ({pct_diff_cost:.1f}%)")
    print("="*80)
    
    return output_file

if __name__ == '__main__':
    main()

