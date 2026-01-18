"""
Generate comprehensive comparison table of all time series models
Note: ROC/AUC are for classification, not regression. Using regression metrics instead.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

# For Prophet and SARIMAX
try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_SARIMAX = True
except ImportError:
    HAS_SARIMAX = False

def prepare_features(data, target_col='calls'):
    """Create time-based features"""
    features_df = data.copy()
    features_df['day_of_week'] = features_df.index.dayofweek
    features_df['day_of_month'] = features_df.index.day
    features_df['month'] = features_df.index.month
    features_df['lag_1'] = features_df[target_col].shift(1)
    features_df['lag_7'] = features_df[target_col].shift(7)
    features_df['rolling_mean_7'] = features_df[target_col].rolling(window=7).mean()
    return features_df.dropna()

def train_moving_average(train_data, test_data, target_col='calls', window=7):
    """Moving average model"""
    predictions = []
    for i in range(len(test_data)):
        if i < window:
            lookback = pd.concat([train_data[target_col].tail(window-i), 
                                 pd.Series(test_data[target_col].iloc[:i])])
        else:
            lookback = test_data[target_col].iloc[i-window:i]
        predictions.append(lookback.mean())
    return np.array(predictions)

def train_linear_regression(train_data, test_data, target_col='calls'):
    """Linear regression model"""
    train_features = prepare_features(train_data, target_col)
    test_features = prepare_features(test_data, target_col)
    
    feature_cols = ['day_of_week', 'day_of_month', 'month', 'lag_1', 'lag_7', 'rolling_mean_7']
    
    X_train = train_features[feature_cols].values
    y_train = train_features[target_col].values
    
    # Align test data
    test_actual_indices = test_data.index.intersection(test_features.index)
    X_test = test_features.loc[test_actual_indices, feature_cols].values
    y_test = test_data.loc[test_actual_indices, target_col].values
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    return predictions, y_test, test_actual_indices

def train_prophet_model(train_data, test_data, target_col='calls'):
    """Prophet model"""
    if not HAS_PROPHET:
        return None, None, None
    
    prophet_train = pd.DataFrame({
        'ds': train_data.index,
        'y': train_data[target_col].values
    })
    
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.fit(prophet_train)
    
    prophet_test = pd.DataFrame({'ds': test_data.index})
    forecast = model.predict(prophet_test)
    predictions = forecast['yhat'].values
    
    return predictions, test_data[target_col].values, test_data.index

def train_sarimax_model(train_data, test_data, target_col='calls'):
    """SARIMAX model"""
    if not HAS_SARIMAX:
        return None, None, None
    
    try:
        model = SARIMAX(
            train_data[target_col],
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        fitted_model = model.fit(disp=False, maxiter=50)
        forecast = fitted_model.forecast(steps=len(test_data))
        predictions = forecast.values if hasattr(forecast, 'values') else np.array(forecast)
        return predictions, test_data[target_col].values, test_data.index
    except:
        return None, None, None

def train_gradient_boosting(train_data, test_data, target_col='calls'):
    """Gradient Boosting model (XGBoost alternative)"""
    train_features = prepare_features(train_data, target_col)
    test_features = prepare_features(test_data, target_col)
    
    feature_cols = ['day_of_week', 'day_of_month', 'month', 'lag_1', 'lag_7', 'rolling_mean_7']
    
    X_train = train_features[feature_cols].values
    y_train = train_features[target_col].values
    
    test_actual_indices = test_data.index.intersection(test_features.index)
    X_test = test_features.loc[test_actual_indices, feature_cols].values
    y_test = test_data.loc[test_actual_indices, target_col].values
    
    model = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    return predictions, y_test, test_actual_indices

def calculate_metrics(y_true, y_pred, model_name):
    """Calculate all regression metrics"""
    if y_true is None or y_pred is None:
        return None
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)
    
    # Mean Absolute Percentage Accuracy (100 - MAPE)
    accuracy_score = 100 - mape
    
    return {
        'Model': model_name,
        'R² Score': r2,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE (%)': mape,
        'Accuracy Score (%)': accuracy_score
    }

def main():
    print("="*80)
    print("GENERATING MODEL COMPARISON TABLE")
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
    
    print(f"✓ Training: {len(train_data)} days, Test: {len(test_data)} days")
    
    # Train all models
    results = []
    
    print("\n[2] Training all models...")
    
    # 1. Moving Average
    print("  Training Moving Average...")
    ma_predictions = train_moving_average(train_data, test_data)
    ma_metrics = calculate_metrics(test_data['calls'].values, ma_predictions, "Moving Average")
    if ma_metrics:
        results.append(ma_metrics)
    
    # 2. Linear Regression
    print("  Training Linear Regression...")
    try:
        lr_predictions, lr_actual, lr_dates = train_linear_regression(train_data, test_data)
        lr_metrics = calculate_metrics(lr_actual, lr_predictions, "Linear Regression")
        if lr_metrics:
            results.append(lr_metrics)
    except Exception as e:
        print(f"    ⚠ Linear Regression failed: {e}")
    
    # 3. Prophet
    print("  Training Prophet...")
    if HAS_PROPHET:
        try:
            prop_predictions, prop_actual, prop_dates = train_prophet_model(train_data, test_data)
            if prop_predictions is not None:
                prop_metrics = calculate_metrics(prop_actual, prop_predictions, "Prophet")
                if prop_metrics:
                    results.append(prop_metrics)
        except Exception as e:
            print(f"    ⚠ Prophet failed: {e}")
    else:
        print("    ⚠ Prophet not available")
    
    # 4. SARIMAX
    print("  Training SARIMAX...")
    if HAS_SARIMAX:
        try:
            sar_predictions, sar_actual, sar_dates = train_sarimax_model(train_data, test_data)
            if sar_predictions is not None:
                sar_metrics = calculate_metrics(sar_actual, sar_predictions, "SARIMAX")
                if sar_metrics:
                    results.append(sar_metrics)
        except Exception as e:
            print(f"    ⚠ SARIMAX failed: {e}")
    else:
        print("    ⚠ SARIMAX not available")
    
    # 5. Gradient Boosting (XGBoost alternative)
    print("  Training Gradient Boosting (XGBoost alternative)...")
    try:
        gb_predictions, gb_actual, gb_dates = train_gradient_boosting(train_data, test_data)
        gb_metrics = calculate_metrics(gb_actual, gb_predictions, "Gradient Boosting")
        if gb_metrics:
            results.append(gb_metrics)
    except Exception as e:
        print(f"    ⚠ Gradient Boosting failed: {e}")
    
    # Create comparison DataFrame
    if not results:
        print("\n✗ No models successfully trained!")
        return
    
    comparison_df = pd.DataFrame(results)
    
    # Sort by R² score (best first)
    comparison_df = comparison_df.sort_values('R² Score', ascending=False).reset_index(drop=True)
    
    # Add recommendations
    print("\n[3] Generating recommendations...")
    
    best_r2 = comparison_df.loc[0, 'Model']
    best_mape = comparison_df.loc[comparison_df['MAPE (%)'].idxmin(), 'Model']
    best_rmse = comparison_df.loc[comparison_df['RMSE'].idxmin(), 'Model']
    
    recommendations = []
    for idx, row in comparison_df.iterrows():
        model_name = row['Model']
        rec = []
        
        if model_name == best_r2:
            rec.append("Best R² (best overall fit)")
        if model_name == best_mape:
            rec.append("Best MAPE (lowest percentage error)")
        if model_name == best_rmse:
            rec.append("Best RMSE (lowest absolute error)")
        
        if row['R² Score'] > 0.85 and row['MAPE (%)'] < 15:
            rec.append("Excellent performance")
        elif row['R² Score'] > 0.75 and row['MAPE (%)'] < 20:
            rec.append("Good performance")
        elif row['R² Score'] > 0.5:
            rec.append("Acceptable performance")
        else:
            rec.append("Needs improvement")
        
        recommendations.append(" | ".join(rec) if rec else "Consider for specific use cases")
    
    comparison_df['Recommendation'] = recommendations
    
    # Format numbers for display
    comparison_df['R² Score'] = comparison_df['R² Score'].round(3)
    comparison_df['RMSE'] = comparison_df['RMSE'].round(2)
    comparison_df['MAE'] = comparison_df['MAE'].round(2)
    comparison_df['MAPE (%)'] = comparison_df['MAPE (%)'].round(2)
    comparison_df['Accuracy Score (%)'] = comparison_df['Accuracy Score (%)'].round(2)
    
    # Display table
    print("\n" + "="*80)
    print("MODEL PERFORMANCE COMPARISON TABLE")
    print("="*80)
    print("\nNote: ROC/AUC are classification metrics, not applicable to regression.")
    print("Using regression metrics: R² Score, RMSE, MAE, MAPE, Accuracy Score")
    print("\n" + comparison_df.to_string(index=False))
    
    # Save to CSV
    output_file = f'{data_dir}/model_comparison_table.csv'
    comparison_df.to_csv(output_file, index=False)
    print(f"\n✓ Comparison table saved to: {output_file}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY & RECOMMENDATIONS")
    print("="*80)
    print(f"\n🏆 Best Overall Model (Highest R²): {best_r2}")
    print(f"🎯 Most Accurate Model (Lowest MAPE): {best_mape}")
    print(f"📉 Lowest Error Model (Lowest RMSE): {best_rmse}")
    
    print("\n📊 Model Rankings:")
    for idx, row in comparison_df.iterrows():
        print(f"  {idx+1}. {row['Model']}: R²={row['R² Score']:.3f}, MAPE={row['MAPE (%)']:.2f}%")
    
    print("\n💡 Recommendation for Production:")
    # Find best balanced model
    best_balanced = comparison_df.loc[
        (comparison_df['R² Score'] > 0.8) & 
        (comparison_df['MAPE (%)'] < 15)
    ]
    
    if len(best_balanced) > 0:
        recommended = best_balanced.iloc[0]
        print(f"   → Use {recommended['Model']} for production")
        print(f"     (R²: {recommended['R² Score']:.3f}, MAPE: {recommended['MAPE (%)']:.2f}%)")
    else:
        best_overall = comparison_df.iloc[0]
        print(f"   → Use {best_overall['Model']} for production")
        print(f"     (R²: {best_overall['R² Score']:.3f}, MAPE: {best_overall['MAPE (%)']:.2f}%)")
    
    print("="*80)
    
    return comparison_df

if __name__ == '__main__':
    comparison_df = main()

