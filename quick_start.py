"""
Quick Start Example for Time Series Prediction
This script demonstrates how to use the time series modeling framework
"""

from time_series_modeling import TimeSeriesAnalyzer, TimeSeriesPredictor
import pandas as pd

def analyze_calls_data():
    """Example: Analyze and predict calls data"""
    print("="*60)
    print("CALLS DATA ANALYSIS")
    print("="*60)
    
    # Load data
    calls_df = pd.read_csv('case_data_calls.csv', sep=';')
    
    # 1. Exploratory Data Analysis
    analyzer = TimeSeriesAnalyzer(calls_df, 'date', 'calls', 'Calls')
    analyzer.explore_data()
    analyzer.visualize_timeseries()
    analyzer.check_stationarity()
    analyzer.seasonal_decompose(period=7)
    
    # 2. Prepare data for modeling
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'value'})
    
    # 3. Split into train and test
    split_idx = int(len(calls_data) * 0.8)
    train = calls_data.iloc[:split_idx]
    test = calls_data.iloc[split_idx:]
    
    print(f"\nTrain size: {len(train)}, Test size: {len(test)}")
    
    # 4. Train models
    predictor = TimeSeriesPredictor(train, test, 'value')
    
    # Train ARIMA
    predictor.arima_model(order=(5, 1, 0))
    
    # Train Prophet
    predictor.prophet_model()
    
    # Train XGBoost
    predictor.xgboost_model()
    
    # 5. Compare and visualize
    comparison = predictor.compare_models()
    predictor.plot_predictions()
    
    return predictor, comparison


def analyze_reservations_data():
    """Example: Analyze and predict reservations data with extra regressors"""
    print("\n" + "="*60)
    print("RESERVATIONS DATA ANALYSIS")
    print("="*60)
    
    # Load data
    reservations_df = pd.read_csv('case_data_reservations.csv', sep=';')
    
    # 1. Exploratory Data Analysis
    analyzer = TimeSeriesAnalyzer(
        reservations_df, 'date', 'total_reservations', 'Reservations')
    analyzer.explore_data()
    analyzer.visualize_timeseries()
    analyzer.check_stationarity()
    analyzer.seasonal_decompose(period=7)
    
    # 2. Prepare data for modeling
    reservations_data = reservations_df.copy()
    reservations_data['date'] = pd.to_datetime(
        reservations_data['date'], format='%d-%m-%Y')
    reservations_data = reservations_data.sort_values('date').set_index('date')
    reservations_data = reservations_data.rename(
        columns={'total_reservations': 'value'})
    
    # 3. Split into train and test
    split_idx = int(len(reservations_data) * 0.8)
    train = reservations_data.iloc[:split_idx]
    test = reservations_data.iloc[split_idx:]
    
    print(f"\nTrain size: {len(train)}, Test size: {len(test)}")
    
    # 4. Train models
    predictor = TimeSeriesPredictor(train, test, 'value')
    
    # Train ARIMA
    predictor.arima_model(order=(5, 1, 0))
    
    # Train Prophet with extra regressors
    extra_regressors = ['reservations_2months_advance', 'summer_break', 
                       'christmas_break', 'special_day']
    predictor.prophet_model(extra_regressors=extra_regressors)
    
    # Train XGBoost
    predictor.xgboost_model()
    
    # 5. Compare and visualize
    comparison = predictor.compare_models()
    predictor.plot_predictions()
    
    return predictor, comparison


if __name__ == "__main__":
    # Run analysis on both datasets
    print("Starting Time Series Analysis...\n")
    
    # Analyze calls
    calls_predictor, calls_comparison = analyze_calls_data()
    
    # Analyze reservations
    res_predictor, res_comparison = analyze_reservations_data()
    
    # Summary
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("\nCheck the generated PNG files for visualizations:")
    print("- Calls_eda.png, Calls_decomposition.png")
    print("- Reservations_eda.png, Reservations_decomposition.png")
    print("- model_predictions_comparison.png")

