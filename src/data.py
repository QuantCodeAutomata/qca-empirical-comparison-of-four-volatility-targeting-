"""
Data fetching and preprocessing module for volatility-targeting experiments.

Fetches:
- IVV ETF daily adjusted-close prices from massive API
- Daily Federal Funds Effective Rate from FRED

Conventions:
- IVV returns: close-to-close total returns including dividends (r_k = P_k/P_{k-1} - 1)
- Risk-free rate: ACT/360 convention (r_k_rf = y_k / 360)
- Alignment: IVV trading-day calendar as master, forward-fill DFF
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple
import pandas_datareader as pdr
from datetime import datetime, timedelta

try:
    from massive import RESTClient
    MASSIVE_AVAILABLE = True
except ImportError:
    MASSIVE_AVAILABLE = False

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False


def fetch_ivv_data(start_date: str = "2000-06-05", end_date: str = "2025-04-09") -> pd.DataFrame:
    """
    Fetch IVV ETF daily adjusted-close prices.
    
    Tries massive API first, falls back to yfinance if not available.
    
    Parameters
    ----------
    start_date : str
        Start date in YYYY-MM-DD format (one day before analysis start for first return)
    end_date : str
        End date in YYYY-MM-DD format
        
    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and 'adjusted_close' column
    """
    # Try massive API first
    api_key = os.getenv("MASSIVE_TOKEN")
    if api_key and MASSIVE_AVAILABLE:
        try:
            print("Fetching IVV data using massive API...")
            client = RESTClient(api_key=api_key)
            ticker = "IVV"
            
            # Fetch daily bars (1 day aggregates)
            aggs = []
            for agg in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start_date,
                to=end_date,
                limit=50000
            ):
                aggs.append(agg)
            
            if not aggs:
                raise ValueError(f"No data fetched for {ticker} between {start_date} and {end_date}")
            
            # Convert to DataFrame
            df = pd.DataFrame([
                {
                    'date': pd.Timestamp(agg['timestamp'], unit='ms', tz='UTC').tz_convert('America/New_York').tz_localize(None),
                    'close': agg['close'],
                    'volume': agg['volume']
                }
                for agg in aggs
            ])
            
            df = df.set_index('date').sort_index()
            
            # Use close as adjusted close (massive API provides split-adjusted data)
            df['adjusted_close'] = df['close']
            
            return df[['adjusted_close']]
        except Exception as e:
            print(f"massive API failed: {e}, falling back to yfinance...")
    
    # Fallback to yfinance
    if YFINANCE_AVAILABLE:
        print("Fetching IVV data using yfinance...")
        df = yf.download('IVV', start=start_date, end=end_date, auto_adjust=True, progress=False)
        
        if df.empty:
            raise ValueError(f"No data fetched for IVV between {start_date} and {end_date}")
        
        # yfinance returns 'Close' column (adjusted)
        df_result = pd.DataFrame()
        df_result['adjusted_close'] = df['Close']
        df_result.index.name = 'date'
        
        return df_result
    
    raise ValueError("Neither massive API nor yfinance is available for data fetching")


def fetch_fed_funds_rate(start_date: str = "2000-06-05", end_date: str = "2025-04-09") -> pd.Series:
    """
    Fetch Daily Federal Funds Effective Rate from FRED.
    
    Parameters
    ----------
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
        
    Returns
    -------
    pd.Series
        Series with DatetimeIndex and DFF values in decimal form (e.g., 0.05 for 5%)
    """
    try:
        # Fetch from FRED
        dff = pdr.DataReader('DFF', 'fred', start_date, end_date)
        
        # Convert from percent to decimal
        dff_series = dff['DFF'] / 100.0
        
        return dff_series
    except Exception as e:
        raise ValueError(f"Failed to fetch DFF from FRED: {e}")


def align_data(
    ivv_df: pd.DataFrame,
    dff_series: pd.Series,
    analysis_start: str = "2000-06-06",
    analysis_end: str = "2025-04-09"
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Align IVV and DFF data to common trading-day calendar and compute returns.
    
    Parameters
    ----------
    ivv_df : pd.DataFrame
        IVV data with 'adjusted_close' column
    dff_series : pd.Series
        Federal Funds rate series in decimal form
    analysis_start : str
        Analysis period start date
    analysis_end : str
        Analysis period end date
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, pd.Series]
        - dates: DatetimeIndex of trading days
        - r_k: IVV returns (close-to-close total returns)
        - r_k_rf: Daily risk-free returns (ACT/360 convention)
    """
    # Filter IVV to analysis period
    ivv_df = ivv_df.loc[analysis_start:analysis_end]
    
    # Compute IVV returns: r_k = P_k / P_{k-1} - 1
    ivv_returns = ivv_df['adjusted_close'].pct_change().dropna()
    
    # Align DFF to IVV trading days using forward-fill
    dff_aligned = dff_series.reindex(ivv_returns.index, method='ffill')
    
    # Convert annualized DFF to daily returns using ACT/360
    # r_k_rf = y_k / 360
    rf_returns = dff_aligned / 360.0
    
    # Ensure alignment
    common_index = ivv_returns.index.intersection(rf_returns.index)
    ivv_returns = ivv_returns.loc[common_index]
    rf_returns = rf_returns.loc[common_index]
    
    return common_index, ivv_returns, rf_returns


def load_experiment_data() -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """
    Load and prepare all data for Experiment 1.
    
    Returns
    -------
    Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]
        - dates: Trading day dates
        - r_k: IVV returns as numpy array
        - r_k_rf: Risk-free returns as numpy array
    """
    print("Fetching IVV data from massive API...")
    ivv_df = fetch_ivv_data()
    
    print("Fetching Federal Funds Rate from FRED...")
    dff_series = fetch_fed_funds_rate()
    
    print("Aligning data and computing returns...")
    dates, r_k, r_k_rf = align_data(ivv_df, dff_series)
    
    print(f"Data loaded: {len(dates)} trading days from {dates[0]} to {dates[-1]}")
    
    return dates, r_k.values, r_k_rf.values
