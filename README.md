# Call Center Planning: Data-Driven Headcount Optimization
## MI.com - Complete Solution for Call Center Planning

A comprehensive solution that satisfies all requirements from the problem statement:
- ✅ **Insights from past data** - Comprehensive EDA and pattern analysis
- ✅ **Model to predict call volume** - Multiple time series models with comparison
- ✅ **Headcount planning** - Data-driven staffing calculations based on forecasts
- ✅ **Feasibility analysis** - Technical, operational, and business feasibility assessment
- ✅ **10-slide presentation deck** - Ready-to-present deck for Head of Call Center

## Overview

This solution provides:
- **Exploratory Data Analysis (EDA)** with visualizations and statistical tests
- **Multiple Time Series Models**: ARIMA, Prophet, XGBoost, and LSTM
- **Model Comparison** with comprehensive evaluation metrics
- **Headcount Planning Module** - Converts forecasts into staffing requirements
- **Cost-Benefit Analysis** - Financial impact of optimized staffing
- **Feasibility Analysis** - Technical, operational, and business assessment
- **Presentation Deck Generator** - 10-slide markdown presentation (ready for PowerPoint conversion)

## Dataset

### 1. Calls Data (`case_data_calls.csv`)
- **Period**: January 2013 - February 2016 (1,155 days)
- **Features**: 
  - `date`: Date (format: dd-mm-yyyy)
  - `calls`: Number of calls per day
  - `weekday`: Day of week (1=Monday, 7=Sunday)

### 2. Reservations Data (`case_data_reservations.csv`)
- **Period**: January 2014 - February 2016 (791 days)
- **Features**:
  - `date`: Date (format: dd-mm-yyyy)
  - `reservations_2months_advance`: Advanced reservations
  - `total_reservations`: Total daily reservations
  - `summer_break`: Binary indicator (0/1)
  - `christmas_break`: Binary indicator (0/1)
  - `special_day`: Binary indicator (0/1)

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

**Note**: TensorFlow is optional and only needed for LSTM models. If you don't need LSTM, you can comment it out in `requirements.txt`.

## Usage

### Option 1: Run Complete Analysis (RECOMMENDED)

Run the **complete analysis script** that satisfies all requirements:
```bash
python complete_analysis.py
```

This will:
- ✅ Load both datasets
- ✅ Perform comprehensive EDA with insights
- ✅ Train multiple time series models (ARIMA, Prophet, XGBoost)
- ✅ Compare model performance and select best model
- ✅ Generate call volume forecasts
- ✅ Calculate headcount requirements based on forecasts
- ✅ Perform feasibility analysis (technical, operational, business)
- ✅ Generate 10-slide presentation deck (markdown format)
- ✅ Create all visualizations and summaries

**Output Files Generated:**
- `call_center_planning_presentation.md` - **10-slide presentation deck**
- `Calls_eda.png` - Exploratory data analysis
- `Calls_decomposition.png` - Seasonal decomposition
- `model_predictions_comparison.png` - Model performance comparison
- `headcount_planning.png` - Headcount planning visualization

### Option 2: Run Individual Components

Run individual analysis scripts:
```bash
# Time series modeling only
python time_series_modeling.py

# Quick start example
python quick_start.py
```

### Option 2: Use in Python/Jupyter Notebook

Import the classes and use them interactively:

```python
from time_series_modeling import TimeSeriesAnalyzer, TimeSeriesPredictor
import pandas as pd

# Load data
calls_df = pd.read_csv('case_data_calls.csv', sep=';')

# Analyze
analyzer = TimeSeriesAnalyzer(calls_df, 'date', 'calls', 'Calls')
analyzer.explore_data()
analyzer.visualize_timeseries()
analyzer.check_stationarity()

# Prepare data for prediction
calls_data = calls_df.copy()
calls_data['date'] = pd.to_datetime(calls_data['date'], format='%d-%m-%Y')
calls_data = calls_data.sort_values('date').set_index('date')
calls_data = calls_data.rename(columns={'calls': 'value'})

# Split train/test
split_idx = int(len(calls_data) * 0.8)
train = calls_data.iloc[:split_idx]
test = calls_data.iloc[split_idx:]

# Train models
predictor = TimeSeriesPredictor(train, test, 'value')
predictor.arima_model(order=(5, 1, 0))
predictor.prophet_model()
predictor.xgboost_model()

# Compare and visualize
predictor.compare_models()
predictor.plot_predictions()
```

## Models Included

### 1. ARIMA (AutoRegressive Integrated Moving Average)
- Classical time series model
- Good for linear trends and seasonality
- Requires stationary data (differencing applied automatically)

### 2. Prophet (Facebook)
- Robust to missing data and outliers
- Handles holidays and seasonality automatically
- Can include extra regressors

### 3. XGBoost (Gradient Boosting)
- Creates features from lags and rolling statistics
- Handles non-linear relationships well
- Fast training and prediction

### 4. LSTM (Long Short-Term Memory)
- Deep learning approach
- Captures complex patterns in sequential data
- Requires TensorFlow (optional dependency)

## Model Selection Guide

Choose a model based on your needs:

| Model | Best For | Pros | Cons |
|-------|----------|------|------|
| **ARIMA** | Linear trends, clear seasonality | Interpretable, fast | Assumes linearity |
| **Prophet** | Business time series with holidays | Handles outliers well, automatic seasonality | Less flexible for complex patterns |
| **XGBoost** | Non-linear relationships, feature-rich data | Highly flexible, handles non-linearities | Requires feature engineering |
| **LSTM** | Complex patterns, long-term dependencies | Captures complex relationships | Slow, needs more data |

## Evaluation Metrics

The framework calculates:
- **MAE** (Mean Absolute Error): Average prediction error
- **RMSE** (Root Mean Squared Error): Penalizes larger errors more
- **MAPE** (Mean Absolute Percentage Error): Percentage-based error metric

Lower values indicate better performance for all metrics.

## Output Files

The script generates:
- `Calls_eda.png`: EDA visualizations for calls data
- `Calls_decomposition.png`: Seasonal decomposition for calls
- `Reservations_eda.png`: EDA visualizations for reservations data
- `Reservations_decomposition.png`: Seasonal decomposition for reservations
- `model_predictions_comparison.png`: Comparison of all model predictions

## Customization

### Adjusting Train/Test Split
Change the split ratio (default is 80/20):
```python
split_idx = int(len(data) * 0.7)  # 70% train, 30% test
```

### Tuning ARIMA Parameters
Experiment with different orders:
```python
predictor.arima_model(order=(p, d, q))  # p: AR, d: differencing, q: MA
```

### Adding Extra Regressors to Prophet
For reservations data:
```python
extra_regressors = ['reservations_2months_advance', 'summer_break', 
                   'christmas_break', 'special_day']
predictor.prophet_model(extra_regressors=extra_regressors)
```

### Adjusting LSTM Parameters
```python
predictor.lstm_model(n_steps=60,  # Lookback window
                     epochs=50,    # Training epochs
                     batch_size=32)
```

## Tips for Best Results

1. **Start with EDA**: Understand your data patterns before modeling
2. **Check Stationarity**: Non-stationary data may need differencing
3. **Consider Seasonality**: Weekly patterns (period=7) are common in business data
4. **Compare Models**: Run multiple models and compare metrics
5. **Feature Engineering**: For XGBoost, add relevant features (holidays, events)
6. **Hyperparameter Tuning**: Fine-tune model parameters for better performance

## Troubleshooting

### Import Errors
- Make sure all packages are installed: `pip install -r requirements.txt`
- TensorFlow is optional - LSTM will be skipped if not available

### Model Convergence Issues
- Try simpler ARIMA orders: `(2, 1, 0)` or `(1, 1, 1)`
- For Prophet, reduce seasonality modes if data is insufficient

### Memory Issues
- Reduce LSTM `n_steps` parameter
- Use smaller batch sizes for LSTM

## Solution Components

### 1. Time Series Modeling (`time_series_modeling.py`)
- Multiple predictive models (ARIMA, Prophet, XGBoost, LSTM)
- Model evaluation and comparison
- Forecast generation

### 2. Headcount Planning (`headcount_planner.py`)
- Converts call volume forecasts to staffing requirements
- Based on Erlang C methodology (call center queuing theory)
- Accounts for service level targets, call duration, agent utilization
- Cost calculations included

### 3. Presentation Deck Generator (`presentation_deck_generator.py`)
- Generates 10-slide markdown presentation
- Includes all required sections:
  1. Executive Summary
  2. Data Overview and Key Insights
  3. Seasonal Patterns and Trends
  4. Predictive Model Development
  5. Call Volume Forecasting Results
  6. Headcount Planning Model
  7. Cost-Benefit Analysis
  8. Implementation Feasibility
  9. Implementation Roadmap
  10. Recommendations and Next Steps

### 4. Complete Analysis (`complete_analysis.py`)
- Main script that runs entire workflow
- Generates all outputs required by problem statement
- Creates presentation-ready deliverables

## Requirements Satisfied

✅ **Insights from past data**
- Comprehensive EDA with visualizations
- Pattern analysis (weekly, monthly, seasonal)
- Statistical summaries and trends

✅ **Model to predict call volume**
- Multiple time series models tested
- Best model selected based on performance metrics
- Daily forecasts with confidence intervals

✅ **Headcount planning**
- Data-driven staffing calculations
- Service level targets incorporated (80% target)
- Cost analysis included

✅ **Feasibility of model implementation**
- Technical feasibility: HIGH (data available, model accurate)
- Operational feasibility: HIGH (can be automated)
- Business feasibility: HIGH (high ROI, low cost)

✅ **10-slide presentation deck**
- Ready-to-present markdown format
- Can be converted to PowerPoint if needed
- All sections from problem statement included

## Next Steps

1. **Run Complete Analysis**: Execute `python complete_analysis.py`
2. **Review Presentation**: Open `call_center_planning_presentation.md`
3. **Convert to PowerPoint** (optional): Use markdown-to-pptx tools or manual conversion
4. **Present to Head of Call Center**: Use generated deck for presentation
5. **Production Deployment**: Follow implementation roadmap in presentation

## License

This framework is provided for time series analysis and prediction tasks.

