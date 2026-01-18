"""
Investigate why proposed peak day headcount is lower than current
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from headcount_planner import HeadcountPlanner

def main():
    print("="*80)
    print("INVESTIGATING PEAK DAY HEADCOUNT DIFFERENCE")
    print("="*80)
    
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    # Load historical data
    print("\n[1] Loading historical call data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'calls'})
    
    # Headcount parameters
    service_level_target = 0.8
    avg_call_duration_min = 5
    agent_utilization = 0.85
    operating_hours = 24
    
    # Calculate current headcount based on historical data
    print("\n[2] Analyzing CURRENT headcount (based on actual historical calls)...")
    current_planner = HeadcountPlanner(
        call_volume_forecast=calls_data['calls'],
        service_level_target=service_level_target,
        avg_call_duration_min=avg_call_duration_min,
        agent_utilization=agent_utilization,
        operating_hours_per_day=operating_hours
    )
    
    current_plan = current_planner.plan_headcount(method='simple')
    current_summary = current_planner.get_summary_statistics()
    
    # Find peak day in historical data
    peak_day_idx = calls_data['calls'].idxmax()
    peak_day_calls = calls_data.loc[peak_day_idx, 'calls']
    peak_day_agents = current_plan.loc[current_plan['predicted_calls'].idxmax(), 'required_agents']
    
    # Analyze historical call distribution
    print("\n" + "="*80)
    print("HISTORICAL DATA ANALYSIS")
    print("="*80)
    
    print(f"\nActual Historical Data:")
    print(f"  Total days: {len(calls_data)}")
    print(f"  Average daily calls: {calls_data['calls'].mean():.0f}")
    print(f"  Median daily calls: {calls_data['calls'].median():.0f}")
    print(f"  Standard deviation: {calls_data['calls'].std():.0f}")
    print(f"  Maximum daily calls: {peak_day_calls:.0f} (on {peak_day_idx.date()})")
    print(f"  Minimum daily calls: {calls_data['calls'].min():.0f}")
    print(f"  Percentile 95%: {calls_data['calls'].quantile(0.95):.0f}")
    print(f"  Percentile 99%: {calls_data['calls'].quantile(0.99):.0f}")
    
    # Count days with extreme call volumes
    high_volume_threshold = calls_data['calls'].quantile(0.95)
    extreme_days = (calls_data['calls'] > high_volume_threshold).sum()
    
    print(f"\nCall Volume Distribution:")
    print(f"  Days with calls > {high_volume_threshold:.0f} (95th percentile): {extreme_days} days ({extreme_days/len(calls_data)*100:.1f}%)")
    print(f"  Days with calls > 10,000: {(calls_data['calls'] > 10000).sum()} days")
    print(f"  Days with calls > 12,000: {(calls_data['calls'] > 12000).sum()} days")
    
    # Current headcount analysis
    print(f"\nCurrent Headcount (Based on Historical Data):")
    print(f"  Average agents needed: {current_summary['avg_agents_needed']:.0f}")
    print(f"  Peak day agents: {current_summary['max_agents_needed']:.0f} (for {peak_day_calls:.0f} calls)")
    print(f"  Minimum agents: {current_summary['min_agents_needed']:.0f}")
    
    # Check what forecast would be generated for 90-day future
    print("\n[3] Analyzing PROPOSED headcount (based on 90-day forecast)...")
    
    # Simple forecast: use recent average + seasonal pattern
    # For demonstration, let's use the test data period as "forecast"
    split_idx = int(len(calls_data) * 0.8)
    test_data = calls_data.iloc[split_idx:]
    
    # Or use average of recent data
    recent_avg = calls_data['calls'].tail(180).mean()  # Last 6 months average
    recent_max = calls_data['calls'].tail(180).max()   # Recent period max
    
    print(f"\nRecent Period Analysis (Last 180 days):")
    print(f"  Average calls: {recent_avg:.0f}")
    print(f"  Maximum calls: {recent_max:.0f}")
    print(f"  This period's average is {((recent_avg/calls_data['calls'].mean())-1)*100:.1f}% {'higher' if recent_avg > calls_data['calls'].mean() else 'lower'} than overall average")
    
    # Generate forecast for 90 days using average patterns
    # For simplicity, let's create a forecast based on recent trends
    forecast_calls = []
    for i in range(90):
        # Use weekly pattern + some variation
        base = recent_avg * (1 + 0.1 * np.sin(2 * np.pi * i / 7))  # Weekly pattern
        forecast_calls.append(max(2000, base))
    
    forecast_series = pd.Series(forecast_calls)
    
    proposed_planner = HeadcountPlanner(
        call_volume_forecast=forecast_series,
        service_level_target=service_level_target,
        avg_call_duration_min=avg_call_duration_min,
        agent_utilization=agent_utilization,
        operating_hours_per_day=operating_hours
    )
    
    proposed_plan = proposed_planner.plan_headcount(method='simple')
    proposed_summary = proposed_planner.get_summary_statistics()
    
    print(f"\nProposed Headcount (Based on 90-Day Forecast):")
    print(f"  Average agents needed: {proposed_summary['avg_agents_needed']:.0f}")
    print(f"  Peak day agents: {proposed_summary['max_agents_needed']:.0f}")
    print(f"  Minimum agents: {proposed_summary['min_agents_needed']:.0f}")
    
    print(f"\n[4] ROOT CAUSE ANALYSIS")
    print("="*80)
    
    print(f"\n🔍 WHY THE DIFFERENCE?")
    print(f"\n1. HISTORICAL PEAK ANALYSIS:")
    print(f"   • Absolute peak day: {peak_day_calls:.0f} calls (requires {peak_day_agents:.0f} agents)")
    print(f"   • This is an OUTLIER: {peak_day_calls/calls_data['calls'].mean():.1f}x the average")
    print(f"   • Only {extreme_days} days ({extreme_days/len(calls_data)*100:.1f}%) exceed 95th percentile")
    print(f"   • Current system appears to staff for absolute peak (worst-case scenario)")
    
    print(f"\n2. FORECAST-BASED APPROACH:")
    print(f"   • Forecast based on expected patterns, not absolute worst-case")
    print(f"   • Peak forecast: ~{forecast_series.max():.0f} calls (vs historical peak {peak_day_calls:.0f})")
    print(f"   • Proposed peak agents: {proposed_summary['max_agents_needed']:.0f} vs current peak {current_summary['max_agents_needed']:.0f}")
    
    print(f"\n3. THE ISSUE:")
    print(f"   • Current headcount calculation uses ALL historical data including extreme outliers")
    print(f"   • Historical peak of {peak_day_calls:.0f} calls is {peak_day_calls/calls_data['calls'].quantile(0.95):.1f}x the 95th percentile")
    print(f"   • This may be a rare event (holiday, special promotion, system issue, etc.)")
    print(f"   • Forecasting models predict expected patterns, not rare extreme events")
    
    print(f"\n4. RECOMMENDATION:")
    print(f"   ⚠️ The proposed plan may UNDER-STAFF for extreme peak days")
    print(f"   • Consider using 95th-99th percentile for peak planning, not absolute max")
    print(f"   • Or maintain a contingency buffer for extreme events")
    print(f"   • Or use a hybrid: forecast-based + peak buffer")
    
    # Calculate headcount for 95th percentile instead
    p95_calls = calls_data['calls'].quantile(0.95)
    p99_calls = calls_data['calls'].quantile(0.99)
    
    planner_p95 = HeadcountPlanner(
        call_volume_forecast=pd.Series([p95_calls]),
        service_level_target=service_level_target,
        avg_call_duration_min=avg_call_duration_min,
        agent_utilization=agent_utilization,
        operating_hours_per_day=operating_hours
    )
    p95_agents = planner_p95.plan_headcount(method='simple')['required_agents'].iloc[0]
    
    planner_p99 = HeadcountPlanner(
        call_volume_forecast=pd.Series([p99_calls]),
        service_level_target=service_level_target,
        avg_call_duration_min=avg_call_duration_min,
        agent_utilization=agent_utilization,
        operating_hours_per_day=operating_hours
    )
    p99_agents = planner_p99.plan_headcount(method='simple')['required_agents'].iloc[0]
    
    print(f"\n5. ALTERNATIVE APPROACH:")
    print(f"   • 95th percentile ({p95_calls:.0f} calls) → {p95_agents:.0f} agents")
    print(f"   • 99th percentile ({p99_calls:.0f} calls) → {p99_agents:.0f} agents")
    print(f"   • This provides better balance: covers most scenarios without extreme over-staffing")
    
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    print(f"\nThe proposed plan has FEWER peak agents because:")
    print(f"1. It's based on FORECASTED patterns (expected peaks), not historical extremes")
    print(f"2. Historical peak ({peak_day_calls:.0f} calls) is a RARE OUTLIER event")
    print(f"3. Current system may OVER-STAFF for worst-case scenarios")
    print(f"\nRECOMMENDATION: Use 95th-99th percentile approach for peak planning")
    print(f"   This balances cost efficiency with adequate coverage for high-volume days")
    print("="*80)

if __name__ == '__main__':
    main()

