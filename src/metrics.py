"""
Performance metrics calculation for volatility-targeting strategies.

Implements metrics from Table 1:
- Volatility Tracking Error (annualized MAE)
- Annualized Return (CAGR)
- Annualized Volatility
- Sharpe Ratio
- Maximum Drawdown
"""

import numpy as np
from typing import Dict


def compute_volatility_tracking_error(
    sigma_hat_ind: np.ndarray,
    sigma_tar: float,
    annualization_factor: float = np.sqrt(252)
) -> float:
    """
    Compute Volatility Tracking Error.
    
    Formula: TE = (1/K) * sum_{k=1}^{K} |sigma_hat_k_ind * sqrt(252) - 0.15|
    
    Parameters
    ----------
    sigma_hat_ind : np.ndarray
        Daily index volatility estimates
    sigma_tar : float
        Daily target volatility
    annualization_factor : float
        Factor to annualize daily volatility (default: sqrt(252))
        
    Returns
    -------
    float
        Annualized volatility tracking error
    """
    # Annualize daily volatility estimates
    sigma_hat_annual = sigma_hat_ind * annualization_factor
    
    # Annualize target
    sigma_tar_annual = sigma_tar * annualization_factor
    
    # Compute MAE
    te = np.mean(np.abs(sigma_hat_annual - sigma_tar_annual))
    
    return te


def compute_annualized_return(
    R_ind: np.ndarray,
    trading_days_per_year: int = 252
) -> float:
    """
    Compute Annualized Return (CAGR).
    
    Formula: AnnReturn = (R_K_ind)^(252/K) - 1
    
    Parameters
    ----------
    R_ind : np.ndarray
        Cumulative index values (starts at 1.0)
    trading_days_per_year : int
        Number of trading days per year (default: 252)
        
    Returns
    -------
    float
        Annualized return (CAGR)
    """
    R_final = R_ind[-1]
    K = len(R_ind) - 1  # Number of returns (R_ind has K+1 elements)
    
    if K == 0 or R_final <= 0:
        return 0.0
    
    ann_return = R_final ** (trading_days_per_year / K) - 1.0
    
    return ann_return


def compute_annualized_volatility(
    r_ind: np.ndarray,
    annualization_factor: float = np.sqrt(252)
) -> float:
    """
    Compute Annualized Volatility.
    
    Formula: AnnVol = std(r_k_ind) * sqrt(252)
    
    Parameters
    ----------
    r_ind : np.ndarray
        Daily index returns
    annualization_factor : float
        Factor to annualize daily volatility (default: sqrt(252))
        
    Returns
    -------
    float
        Annualized volatility
    """
    # Sample standard deviation (ddof=1)
    daily_vol = np.std(r_ind, ddof=1)
    
    ann_vol = daily_vol * annualization_factor
    
    return ann_vol


def compute_sharpe_ratio(
    ann_return: float,
    ann_vol: float
) -> float:
    """
    Compute Sharpe Ratio.
    
    Formula: Sharpe = AnnReturn / AnnVol (no risk-free subtraction)
    
    Parameters
    ----------
    ann_return : float
        Annualized return
    ann_vol : float
        Annualized volatility
        
    Returns
    -------
    float
        Sharpe ratio
    """
    if ann_vol == 0:
        return 0.0
    
    sharpe = ann_return / ann_vol
    
    return sharpe


def compute_maximum_drawdown(R_ind: np.ndarray) -> float:
    """
    Compute Maximum Drawdown.
    
    Formula:
    - running_max_k = max(R_j_ind for j=1..k)
    - DD_k = 1 - R_k_ind / running_max_k
    - MaxDD = max(DD_k for k=1..K)
    
    Parameters
    ----------
    R_ind : np.ndarray
        Cumulative index values (starts at 1.0)
        
    Returns
    -------
    float
        Maximum drawdown
    """
    # Compute running maximum
    running_max = np.maximum.accumulate(R_ind)
    
    # Compute drawdown at each step
    drawdown = 1.0 - R_ind / running_max
    
    # Maximum drawdown
    max_dd = np.max(drawdown)
    
    return max_dd


def compute_all_metrics(
    results: Dict,
    sigma_tar: float
) -> Dict[str, float]:
    """
    Compute all performance metrics for a strategy.
    
    Parameters
    ----------
    results : Dict
        Strategy results from run_* functions
    sigma_tar : float
        Daily target volatility
        
    Returns
    -------
    Dict[str, float]
        Dictionary of all metrics
    """
    # Extract data
    R_ind = results['R_ind']
    r_ind = results['r_ind']
    sigma_hat_ind = results['sigma_hat_ind']
    
    # Compute metrics
    te = compute_volatility_tracking_error(sigma_hat_ind, sigma_tar)
    ann_return = compute_annualized_return(R_ind)
    ann_vol = compute_annualized_volatility(r_ind)
    sharpe = compute_sharpe_ratio(ann_return, ann_vol)
    max_dd = compute_maximum_drawdown(R_ind)
    
    return {
        'Volatility Tracking Error': te,
        'Annualized Return': ann_return,
        'Annualized Volatility': ann_vol,
        'Sharpe Ratio': sharpe,
        'Maximum Drawdown': max_dd
    }


def format_metrics_table(metrics_dict: Dict[str, Dict[str, float]]) -> str:
    """
    Format metrics dictionary as a markdown table.
    
    Parameters
    ----------
    metrics_dict : Dict[str, Dict[str, float]]
        Dictionary mapping strategy names to their metrics
        
    Returns
    -------
    str
        Formatted markdown table
    """
    # Metric names in desired order
    metric_names = [
        'Volatility Tracking Error',
        'Annualized Return',
        'Annualized Volatility',
        'Sharpe Ratio',
        'Maximum Drawdown'
    ]
    
    # Strategy names
    strategy_names = list(metrics_dict.keys())
    
    # Build table header
    header = "| Metric | " + " | ".join(strategy_names) + " |"
    separator = "|" + "|".join(["---"] * (len(strategy_names) + 1)) + "|"
    
    # Build table rows
    rows = []
    for metric in metric_names:
        values = []
        for strategy in strategy_names:
            value = metrics_dict[strategy][metric]
            
            # Format based on metric type
            if metric == 'Sharpe Ratio':
                formatted = f"{value:.2f}"
            elif 'Return' in metric or 'Volatility' in metric or 'Error' in metric or 'Drawdown' in metric:
                formatted = f"{value*100:.1f}%"
            else:
                formatted = f"{value:.4f}"
            
            values.append(formatted)
        
        row = f"| {metric} | " + " | ".join(values) + " |"
        rows.append(row)
    
    # Combine all parts
    table = "\n".join([header, separator] + rows)
    
    return table
