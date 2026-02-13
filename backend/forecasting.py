"""
Time series forecasting module
Uses Prophet for forecasting
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

from statsmodels.tsa.arima.model import ARIMA
from utils.config import FORECAST_PERIODS, FORECAST_FREQ
from utils.helpers import get_numeric_columns, get_datetime_columns


def prepare_time_series_data(df: pd.DataFrame, date_column: str, value_column: str) -> pd.DataFrame:
    """
    Prepare data for time series forecasting
    
    Args:
        df: Input DataFrame
        date_column: Name of date column
        value_column: Name of value column to forecast
        
    Returns:
        Prepared DataFrame with ds and y columns
    """
    df_ts = df[[date_column, value_column]].copy()
    
    # Convert date column to datetime
    df_ts[date_column] = pd.to_datetime(df_ts[date_column], errors='coerce')
    
    # Remove rows with invalid dates
    df_ts = df_ts.dropna(subset=[date_column])
    
    # Sort by date
    df_ts = df_ts.sort_values(by=date_column)
    
    # Rename columns for Prophet
    df_ts = df_ts.rename(columns={date_column: 'ds', value_column: 'y'})
    
    # Remove missing values
    df_ts = df_ts.dropna(subset=['y'])
    
    return df_ts


def forecast_with_prophet(df: pd.DataFrame, periods: int = None, freq: str = 'D') -> Dict[str, any]:
    """
    Forecast using Prophet model
    
    Args:
        df: DataFrame with 'ds' and 'y' columns
        periods: Number of periods to forecast
        freq: Frequency string ('D', 'W', 'M', etc.)
        
    Returns:
        Dictionary with forecast results
    """
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet is not installed. Install with: pip install prophet")
    
    if periods is None:
        periods = FORECAST_PERIODS
    
    # Initialize and fit Prophet model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative'
    )
    
    model.fit(df)
    
    # Create future dataframe
    future = model.make_future_dataframe(periods=periods, freq=freq)
    
    # Make predictions
    forecast = model.predict(future)
    
    # Extract components
    forecast_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    
    # Separate historical and future predictions
    historical = forecast_df.iloc[:-periods].copy()
    future_forecast = forecast_df.iloc[-periods:].copy()
    
    results = {
        'model': model,
        'forecast': forecast_df,
        'historical': historical,
        'future_forecast': future_forecast,
        'trend': forecast[['ds', 'trend']].copy(),
        'seasonal_components': forecast[['ds', 'yearly', 'weekly']].copy() if 'yearly' in forecast.columns else None,
        'periods': periods
    }
    
    return results


def forecast_with_arima(df: pd.DataFrame, periods: int = None, order: Tuple[int, int, int] = None) -> Dict[str, any]:
    """
    Forecast using ARIMA model
    
    Args:
        df: DataFrame with 'ds' and 'y' columns
        periods: Number of periods to forecast
        order: ARIMA order (p, d, q). If None, auto-selects
        
    Returns:
        Dictionary with forecast results
    """
    if periods is None:
        periods = FORECAST_PERIODS
    
    # Prepare data
    ts_data = df.set_index('ds')['y'].sort_index()
    
    # Auto-select order if not provided
    if order is None:
        # Simple auto-selection (can be improved)
        order = (1, 1, 1)
    
    # Fit ARIMA model
    try:
        model = ARIMA(ts_data, order=order)
        fitted_model = model.fit()
    except:
        # Try simpler order if first attempt fails
        order = (1, 0, 0)
        model = ARIMA(ts_data, order=order)
        fitted_model = model.fit()
    
    # Forecast
    forecast_result = fitted_model.forecast(steps=periods)
    forecast_ci = fitted_model.get_forecast(steps=periods).conf_int()
    
    # Create future dates
    last_date = ts_data.index[-1]
    if isinstance(last_date, pd.Timestamp):
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
    else:
        future_dates = pd.date_range(start=pd.Timestamp.now(), periods=periods, freq='D')
    
    # Prepare results
    forecast_df = pd.DataFrame({
        'ds': future_dates,
        'yhat': forecast_result.values,
        'yhat_lower': forecast_ci.iloc[:, 0].values,
        'yhat_upper': forecast_ci.iloc[:, 1].values
    })
    
    results = {
        'model': fitted_model,
        'forecast': forecast_df,
        'historical': df.copy(),
        'order': order,
        'periods': periods
    }
    
    return results


def auto_forecast(df: pd.DataFrame, date_column: str, value_column: str, method: str = 'prophet', periods: int = None) -> Dict[str, any]:
    """
    Automatically perform forecasting
    
    Args:
        df: Input DataFrame
        date_column: Name of date column
        value_column: Name of value column to forecast
        method: 'prophet' or 'arima'
        periods: Number of periods to forecast
        
    Returns:
        Dictionary with forecast results
    """
    # Prepare data
    df_ts = prepare_time_series_data(df, date_column, value_column)
    
    if len(df_ts) < 10:
        raise ValueError("Insufficient data for forecasting. Need at least 10 data points.")
    
    # Perform forecasting
    if method == 'prophet' and PROPHET_AVAILABLE:
        try:
            return forecast_with_prophet(df_ts, periods=periods)
        except Exception as e:
            # Fallback to ARIMA if Prophet fails
            print(f"Prophet failed: {e}. Falling back to ARIMA.")
            return forecast_with_arima(df_ts, periods=periods)
    else:
        return forecast_with_arima(df_ts, periods=periods)
