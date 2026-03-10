"""
Monte Carlo simulation for EWMA volatility estimator confidence bands.

Implements Experiment 2:
- Simulate N=10000 i.i.d. normal return sequences
- Apply normalized EWMA volatility estimator
- Compute 10th-90th percentile bands
"""

import numpy as np
from typing import Tuple
from src.algorithms import EWMAVolatilityEstimator, StrategyParameters


def simulate_monte_carlo_bands(
    params: StrategyParameters,
    K_empirical: int,
    n_simulations: int = 10000,
    n_burnin: int = 252,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate Monte Carlo confidence bands for EWMA volatility estimator.
    
    Parameters
    ----------
    params : StrategyParameters
        Strategy parameters (uses sigma_tar and beta)
    K_empirical : int
        Number of time steps in empirical data (post burn-in)
    n_simulations : int
        Number of Monte Carlo paths (default: 10000)
    n_burnin : int
        Number of observations to discard from start (default: 252)
    random_seed : int
        Random seed for reproducibility
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        - median_band: Median volatility estimate (shape: K_empirical)
        - lower_band: 10th percentile (shape: K_empirical)
        - upper_band: 90th percentile (shape: K_empirical)
    """
    np.random.seed(random_seed)
    
    T_total = n_burnin + K_empirical
    
    print(f"Simulating {n_simulations} paths of length {T_total}...")
    
    # Generate all return paths at once
    # Each path has zero mean and true daily volatility sigma_tar
    returns_matrix = np.random.normal(0, params.sigma_tar, size=(n_simulations, T_total))
    
    print("Applying EWMA estimator to all paths...")
    
    # Apply EWMA estimator to each path
    # Use vectorized operations across simulations
    sigma_matrix = np.zeros((n_simulations, T_total))
    
    raw = np.zeros(n_simulations)
    bpow = 1.0
    
    for t in range(T_total):
        # Update for all paths simultaneously
        bpow *= params.beta
        raw = params.beta * raw + (1 - params.beta) * returns_matrix[:, t]**2
        
        # Compute normalized volatility estimate
        normalization = 1 - bpow
        
        if normalization > 1e-14:
            sigma_matrix[:, t] = np.sqrt(raw / normalization)
        else:
            sigma_matrix[:, t] = 0.0
    
    # Annualize
    sigma_matrix_annual = sigma_matrix * np.sqrt(252)
    
    print("Discarding burn-in period...")
    
    # Discard burn-in
    band_matrix = sigma_matrix_annual[:, n_burnin:]
    
    print("Computing percentile bands...")
    
    # Compute percentiles across simulations at each time step
    median_band = np.percentile(band_matrix, 50, axis=0)
    lower_band = np.percentile(band_matrix, 10, axis=0)
    upper_band = np.percentile(band_matrix, 90, axis=0)
    
    print(f"Band computation complete. Band width: {upper_band.mean() - lower_band.mean():.4f}")
    print(f"Median band value: {median_band.mean():.4f} (expected: {params.sigma_tar * np.sqrt(252):.4f})")
    
    return median_band, lower_band, upper_band


def compute_steady_state_statistics(
    median_band: np.ndarray,
    lower_band: np.ndarray,
    upper_band: np.ndarray,
    n_steps: int = 1000
) -> dict:
    """
    Compute steady-state statistics for the Monte Carlo bands.
    
    Parameters
    ----------
    median_band : np.ndarray
        Median volatility estimates
    lower_band : np.ndarray
        10th percentile band
    upper_band : np.ndarray
        90th percentile band
    n_steps : int
        Number of final steps to average for steady-state (default: 1000)
        
    Returns
    -------
    dict
        Steady-state statistics
    """
    # Use last n_steps for steady-state
    n_steps = min(n_steps, len(median_band))
    
    median_ss = np.mean(median_band[-n_steps:])
    lower_ss = np.mean(lower_band[-n_steps:])
    upper_ss = np.mean(upper_band[-n_steps:])
    
    return {
        'median': median_ss,
        'lower_10th': lower_ss,
        'upper_90th': upper_ss,
        'band_width': upper_ss - lower_ss
    }
