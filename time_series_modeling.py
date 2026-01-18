"""
Time Series Prediction Model Framework
Supports multiple modeling approaches: ARIMA, Prophet, LSTM, XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Time series models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import xgboost as xgb

# For LSTM
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    print("TensorFlow not available. LSTM models will be skipped.")


class TimeSeriesAnalyzer:
    """Comprehensive time series data analysis and visualization"""
    
    def __init__(self, data, date_col, target_col, data_name="Dataset"):
        self.data = data.copy()
        self.date_col = date_col
        self.target_col = target_col
        self.data_name = data_name
        
        # Parse dates and set as index
        self.data[date_col] = pd.to_datetime(self.data[date_col], format='%d-%m-%Y', errors='coerce')
        self.data = self.data.sort_values(date_col).reset_index(drop=True)
        self.ts_data = self.data.set_index(date_col)[target_col]
        
    def explore_data(self):
        """Perform exploratory data analysis"""
        print(f"\n{'='*60}")
        print(f"EXPLORATORY DATA ANALYSIS: {self.data_name}")
        print(f"{'='*60}\n")
        
        print(f"Dataset Shape: {self.data.shape}")
        print(f"Date Range: {self.ts_data.index.min()} to {self.ts_data.index.max()}")
        print(f"Total Days: {len(self.ts_data)}")
        print(f"\nTarget Variable: {self.target_col}")
        print(f"Statistics:")
        print(self.ts_data.describe())
        
        # Missing values
        print(f"\nMissing Values: {self.ts_data.isna().sum()}")
        
        # Basic statistics
        print(f"\nMean: {self.ts_data.mean():.2f}")
        print(f"Std: {self.ts_data.std():.2f}")
        print(f"Min: {self.ts_data.min():.2f}")
        print(f"Max: {self.ts_data.max():.2f}")
        
        return self
    
    def visualize_timeseries(self, figsize=(15, 10)):
        """Create comprehensive time series visualizations"""
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'Time Series Analysis: {self.data_name}', fontsize=16)
        
        # 1. Raw time series
        axes[0, 0].plot(self.ts_data.index, self.ts_data.values)
        axes[0, 0].set_title(f'{self.target_col} Over Time')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel(self.target_col)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Monthly average
        monthly_avg = self.ts_data.resample('M').mean()
        axes[0, 1].plot(monthly_avg.index, monthly_avg.values, marker='o')
        axes[0, 1].set_title('Monthly Average')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel(f'Average {self.target_col}')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Distribution
        axes[1, 0].hist(self.ts_data.values, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].set_title('Distribution')
        axes[1, 0].set_xlabel(self.target_col)
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Boxplot by weekday (if available)
        if 'weekday' in self.data.columns:
            weekday_order = [1, 2, 3, 4, 5, 6, 7]  # Mon to Sun
            weekday_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            data_with_weekday = pd.DataFrame({
                'weekday': self.data['weekday'],
                'value': self.ts_data.values
            })
            data_with_weekday = data_with_weekday[data_with_weekday['weekday'].isin(weekday_order)]
            if not data_with_weekday.empty:
                axes[1, 1].boxplot([data_with_weekday[data_with_weekday['weekday']==d]['value'].values 
                                   for d in weekday_order], labels=weekday_names)
                axes[1, 1].set_title('Distribution by Weekday')
                axes[1, 1].set_xlabel('Weekday')
                axes[1, 1].set_ylabel(self.target_col)
                axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.data_name}_eda.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return self
    
    def check_stationarity(self):
        """Check if time series is stationary using Augmented Dickey-Fuller test"""
        print(f"\n{'='*60}")
        print("STATIONARITY TEST (Augmented Dickey-Fuller)")
        print(f"{'='*60}\n")
        
        result = adfuller(self.ts_data.dropna())
        print(f'ADF Statistic: {result[0]:.6f}')
        print(f'p-value: {result[1]:.6f}')
        print(f'Critical Values:')
        for key, value in result[4].items():
            print(f'\t{key}: {value:.6f}')
        
        if result[1] <= 0.05:
            print("\n✓ Series is STATIONARY (p <= 0.05)")
        else:
            print("\n✗ Series is NON-STATIONARY (p > 0.05)")
            print("  Consider differencing or transformation")
        
        return result[1] <= 0.05
    
    def seasonal_decompose(self, period=7):
        """Decompose time series into trend, seasonal, and residual components"""
        print(f"\n{'='*60}")
        print(f"SEASONAL DECOMPOSITION (period={period})")
        print(f"{'='*60}\n")
        
        # Ensure we have enough data points
        if len(self.ts_data) < 2 * period:
            print(f"Not enough data for seasonal decomposition with period {period}")
            return None
        
        decomposition = seasonal_decompose(self.ts_data, model='additive', period=period)
        
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        fig.suptitle(f'Seasonal Decomposition: {self.data_name}', fontsize=16)
        
        decomposition.observed.plot(ax=axes[0], title='Original')
        decomposition.trend.plot(ax=axes[1], title='Trend')
        decomposition.seasonal.plot(ax=axes[2], title='Seasonal')
        decomposition.resid.plot(ax=axes[3], title='Residual')
        
        for ax in axes:
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.data_name}_decomposition.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return decomposition


class TimeSeriesPredictor:
    """Time series prediction using multiple models"""
    
    def __init__(self, train_data, test_data, target_col='value'):
        self.train_data = train_data.copy()
        self.test_data = test_data.copy()
        self.target_col = target_col
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def train_test_split(self, test_size=0.2):
        """Split data into train and test sets"""
        split_idx = int(len(self.train_data) * (1 - test_size))
        train = self.train_data.iloc[:split_idx]
        test = self.train_data.iloc[split_idx:]
        return train, test
    
    def evaluate_model(self, y_true, y_pred, model_name):
        """Calculate evaluation metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # MAPE (handle division by zero)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'MAPE': mape
        }
        
        self.metrics[model_name] = metrics
        
        print(f"\n{model_name} Metrics:")
        print(f"  MAE:  {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAPE: {mape:.2f}%")
        
        return metrics
    
    def arima_model(self, order=(5, 1, 0), seasonal_order=None):
        """ARIMA model"""
        print(f"\n{'='*60}")
        print(f"TRAINING ARIMA MODEL (order={order})")
        print(f"{'='*60}")
        
        try:
            if seasonal_order:
                model = ARIMA(self.train_data[self.target_col], 
                            order=order, 
                            seasonal_order=seasonal_order)
            else:
                model = ARIMA(self.train_data[self.target_col], order=order)
            
            fitted_model = model.fit()
            self.models['ARIMA'] = fitted_model
            
            # Make predictions
            forecast = fitted_model.forecast(steps=len(self.test_data))
            self.predictions['ARIMA'] = forecast
            
            # Evaluate
            self.evaluate_model(self.test_data[self.target_col].values, forecast, 'ARIMA')
            
            return fitted_model
        except Exception as e:
            print(f"ARIMA model failed: {e}")
            return None
    
    def prophet_model(self, extra_regressors=None):
        """Facebook Prophet model"""
        print(f"\n{'='*60}")
        print("TRAINING PROPHET MODEL")
        print(f"{'='*60}")
        
        try:
            # Prepare data for Prophet
            prophet_train = pd.DataFrame({
                'ds': self.train_data.index,
                'y': self.train_data[self.target_col].values
            })
            
            # Add extra regressors if available
            if extra_regressors:
                for regressor in extra_regressors:
                    if regressor in self.train_data.columns:
                        prophet_train[regressor] = self.train_data[regressor].values
            
            prophet_test = pd.DataFrame({
                'ds': self.test_data.index
            })
            if extra_regressors:
                for regressor in extra_regressors:
                    if regressor in self.test_data.columns:
                        prophet_test[regressor] = self.test_data[regressor].values
            
            # Initialize and fit model
            model = Prophet(yearly_seasonality=True, 
                          weekly_seasonality=True,
                          daily_seasonality=False)
            
            # Add regressors
            if extra_regressors:
                for regressor in extra_regressors:
                    if regressor in prophet_train.columns:
                        model.add_regressor(regressor)
            
            model.fit(prophet_train)
            self.models['Prophet'] = model
            
            # Make predictions
            forecast = model.predict(prophet_test)
            self.predictions['Prophet'] = forecast['yhat'].values
            
            # Evaluate
            self.evaluate_model(self.test_data[self.target_col].values, 
                              forecast['yhat'].values, 'Prophet')
            
            return model
        except Exception as e:
            print(f"Prophet model failed: {e}")
            return None
    
    def xgboost_model(self, features=None, n_estimators=100):
        """XGBoost model for time series"""
        print(f"\n{'='*60}")
        print("TRAINING XGBOOST MODEL")
        print(f"{'='*60}")
        
        try:
            # Create features
            if features is None:
                features = []
                # Add lag features
                for lag in [1, 7, 30]:
                    self.train_data[f'lag_{lag}'] = self.train_data[self.target_col].shift(lag)
                    self.test_data[f'lag_{lag}'] = self.test_data[self.target_col].shift(lag)
                    features.append(f'lag_{lag}')
                
                # Add rolling statistics
                for window in [7, 30]:
                    self.train_data[f'rolling_mean_{window}'] = self.train_data[self.target_col].rolling(window).mean()
                    self.train_data[f'rolling_std_{window}'] = self.train_data[self.target_col].rolling(window).std()
                    self.test_data[f'rolling_mean_{window}'] = self.test_data[self.target_col].rolling(window).mean()
                    self.test_data[f'rolling_std_{window}'] = self.test_data[self.target_col].rolling(window).std()
                    features.extend([f'rolling_mean_{window}', f'rolling_std_{window}'])
                
                # Add datetime features
                self.train_data['day_of_week'] = self.train_data.index.dayofweek
                self.train_data['month'] = self.train_data.index.month
                self.train_data['day_of_year'] = self.train_data.index.dayofyear
                self.test_data['day_of_week'] = self.test_data.index.dayofweek
                self.test_data['month'] = self.test_data.index.month
                self.test_data['day_of_year'] = self.test_data.index.dayofyear
                features.extend(['day_of_week', 'month', 'day_of_year'])
            
            # Prepare training data
            train_X = self.train_data[features].fillna(0)
            train_y = self.train_data[self.target_col]
            test_X = self.test_data[features].fillna(0)
            test_y = self.test_data[self.target_col]
            
            # Remove rows with NaN from lag features
            valid_idx = ~train_X.isna().any(axis=1)
            train_X = train_X[valid_idx]
            train_y = train_y[valid_idx]
            
            # Train model
            model = xgb.XGBRegressor(n_estimators=n_estimators, 
                                    max_depth=6, 
                                    learning_rate=0.1,
                                    random_state=42)
            model.fit(train_X, train_y)
            self.models['XGBoost'] = model
            
            # Make predictions
            test_X_valid = test_X[~test_X.isna().any(axis=1)]
            test_y_valid = test_y[~test_X.isna().any(axis=1)]
            predictions = model.predict(test_X_valid)
            self.predictions['XGBoost'] = predictions
            
            # Evaluate
            self.evaluate_model(test_y_valid.values, predictions, 'XGBoost')
            
            return model
        except Exception as e:
            print(f"XGBoost model failed: {e}")
            return None
    
    def lstm_model(self, n_steps=60, n_features=1, epochs=50, batch_size=32):
        """LSTM model for time series"""
        if not HAS_TENSORFLOW:
            print("TensorFlow not available. Skipping LSTM model.")
            return None
        
        print(f"\n{'='*60}")
        print(f"TRAINING LSTM MODEL (n_steps={n_steps})")
        print(f"{'='*60}")
        
        try:
            # Prepare data
            data = pd.concat([self.train_data[self.target_col], 
                            self.test_data[self.target_col]])
            
            # Normalize
            scaler = MinMaxScaler()
            data_scaled = scaler.fit_transform(data.values.reshape(-1, 1))
            
            # Create sequences
            def create_sequences(data, n_steps):
                X, y = [], []
                for i in range(n_steps, len(data)):
                    X.append(data[i-n_steps:i, 0])
                    y.append(data[i, 0])
                return np.array(X), np.array(y)
            
            train_scaled = data_scaled[:len(self.train_data)]
            test_scaled = data_scaled[len(self.train_data):]
            all_scaled = data_scaled
            
            X_train, y_train = create_sequences(all_scaled[:len(self.train_data)], n_steps)
            X_test, y_test = create_sequences(all_scaled[len(self.train_data)-n_steps:], n_steps)
            
            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], n_features))
            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], n_features))
            
            # Build model
            model = Sequential([
                LSTM(50, activation='relu', return_sequences=True, 
                     input_shape=(n_steps, n_features)),
                Dropout(0.2),
                LSTM(50, activation='relu', return_sequences=False),
                Dropout(0.2),
                Dense(1)
            ])
            model.compile(optimizer='adam', loss='mse')
            
            # Train
            history = model.fit(X_train, y_train, 
                              epochs=epochs, 
                              batch_size=batch_size, 
                              verbose=0,
                              validation_split=0.1)
            
            self.models['LSTM'] = {'model': model, 'scaler': scaler}
            
            # Predict
            predictions_scaled = model.predict(X_test, verbose=0)
            predictions = scaler.inverse_transform(predictions_scaled).flatten()
            self.predictions['LSTM'] = predictions
            
            # Evaluate
            y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            self.evaluate_model(y_test_actual, predictions, 'LSTM')
            
            return model
        except Exception as e:
            print(f"LSTM model failed: {e}")
            return None
    
    def compare_models(self):
        """Compare all trained models"""
        print(f"\n{'='*60}")
        print("MODEL COMPARISON")
        print(f"{'='*60}\n")
        
        if not self.metrics:
            print("No models trained yet!")
            return
        
        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.sort_values('RMSE')
        
        print(comparison_df.to_string())
        print(f"\n✓ Best Model (lowest RMSE): {comparison_df.index[0]}")
        
        return comparison_df
    
    def plot_predictions(self, figsize=(15, 8)):
        """Visualize predictions from all models"""
        if not self.predictions:
            print("No predictions available!")
            return
        
        fig, axes = plt.subplots(len(self.predictions), 1, 
                                figsize=figsize, 
                                sharex=True)
        
        if len(self.predictions) == 1:
            axes = [axes]
        
        for idx, (model_name, pred) in enumerate(self.predictions.items()):
            axes[idx].plot(self.test_data.index[:len(pred)], 
                          self.test_data[self.target_col].values[:len(pred)], 
                          label='Actual', linewidth=2)
            axes[idx].plot(self.test_data.index[:len(pred)], pred, 
                          label='Predicted', linewidth=2, alpha=0.7)
            axes[idx].set_title(f'{model_name} Predictions')
            axes[idx].set_ylabel(self.target_col)
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('Date')
        plt.tight_layout()
        plt.savefig('model_predictions_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main function to run time series analysis and prediction"""
    
    print("="*60)
    print("TIME SERIES PREDICTION MODEL FRAMEWORK")
    print("="*60)
    
    # Load data
    data_dir = "/Users/honluu/Desktop/Take-home Assessment"
    
    print("\nLoading data...")
    calls_df = pd.read_csv(f'{data_dir}/case_data_calls.csv', sep=';')
    reservations_df = pd.read_csv(f'{data_dir}/case_data_reservations.csv', sep=';')
    
    # ========== ANALYZE CALLS DATA ==========
    print("\n" + "="*60)
    print("ANALYZING CALLS DATA")
    print("="*60)
    
    calls_analyzer = TimeSeriesAnalyzer(calls_df, 'date', 'calls', 'Calls')
    calls_analyzer.explore_data()
    calls_analyzer.visualize_timeseries()
    calls_analyzer.check_stationarity()
    calls_analyzer.seasonal_decompose(period=7)
    
    # Prepare calls data for prediction
    calls_data = calls_df.copy()
    calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
    calls_data = calls_data.sort_values('date').set_index('date')
    calls_data = calls_data.rename(columns={'calls': 'value'})
    
    # Split into train and test
    split_idx = int(len(calls_data) * 0.8)
    calls_train = calls_data.iloc[:split_idx]
    calls_test = calls_data.iloc[split_idx:]
    
    # Train models for calls
    calls_predictor = TimeSeriesPredictor(calls_train, calls_test, 'value')
    calls_predictor.arima_model(order=(5, 1, 0))
    calls_predictor.prophet_model()
    calls_predictor.xgboost_model()
    if HAS_TENSORFLOW:
        calls_predictor.lstm_model(n_steps=30, epochs=30)
    
    calls_predictor.compare_models()
    calls_predictor.plot_predictions()
    
    # ========== ANALYZE RESERVATIONS DATA ==========
    print("\n" + "="*60)
    print("ANALYZING RESERVATIONS DATA")
    print("="*60)
    
    reservations_analyzer = TimeSeriesAnalyzer(
        reservations_df, 'date', 'total_reservations', 'Reservations')
    reservations_analyzer.explore_data()
    reservations_analyzer.visualize_timeseries()
    reservations_analyzer.check_stationarity()
    reservations_analyzer.seasonal_decompose(period=7)
    
    # Prepare reservations data for prediction
    reservations_data = reservations_df.copy()
    reservations_data['date'] = pd.to_datetime(reservations_data['date'], format='%d-%m-%Y')
    reservations_data = reservations_data.sort_values('date').set_index('date')
    reservations_data = reservations_data.rename(columns={'total_reservations': 'value'})
    
    # Split into train and test
    split_idx = int(len(reservations_data) * 0.8)
    res_train = reservations_data.iloc[:split_idx]
    res_test = reservations_data.iloc[split_idx:]
    
    # Train models for reservations
    res_predictor = TimeSeriesPredictor(res_train, res_test, 'value')
    res_predictor.arima_model(order=(5, 1, 0))
    
    # Prophet with extra regressors
    extra_regressors = ['reservations_2months_advance', 'summer_break', 
                       'christmas_break', 'special_day']
    res_predictor.prophet_model(extra_regressors=extra_regressors)
    res_predictor.xgboost_model()
    if HAS_TENSORFLOW:
        res_predictor.lstm_model(n_steps=30, epochs=30)
    
    res_predictor.compare_models()
    res_predictor.plot_predictions()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()

