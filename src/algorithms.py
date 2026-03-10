"""
Core algorithms for volatility-targeting strategies.

Implements:
- Normalized EWMA volatility estimator
- Algorithm 1: Open-loop volatility targeting
- Algorithm 2: Closed-loop proportional feedback volatility control
- Algorithm 3: Volatility + leverage control
- IVV buy-and-hold baseline

Mathematical formulas follow the paper methodology exactly.
"""

import numpy as np
from typing import Tuple, Dict, Any
from dataclasses import dataclass


@dataclass
class StrategyParameters:
    """Parameters for volatility-targeting strategies."""
    sigma_tar: float = 0.15 / np.sqrt(252)  # Daily target volatility
    L: float = 1.5  # Leverage limit
    h: int = 126  # EWMA halflife in trading days
    g: float = 50.0  # Algorithm 2 proportional gain
    kappa_min: float = -1.0  # Algorithm 2 clip lower bound
    kappa_max: float = 1.0  # Algorithm 2 clip upper bound
    theta: float = 0.5  # Algorithm 2 smoothing parameter
    g_ell: float = 20.0  # Algorithm 3 leverage gain
    kappa_min_lev: float = -2.0  # Algorithm 3 leverage clip lower bound
    h_long: int = 126  # Algorithm 3 long MA halflife
    h_short: int = 42  # Algorithm 3 short MA halflife
    engagement_delay: int = 10  # Days before engaging controller
    
    @property
    def beta(self) -> float:
        """EWMA decay parameter for risky and index volatility."""
        return np.exp(-np.log(2) / self.h)
    
    @property
    def beta_long(self) -> float:
        """EWMA decay parameter for long MA in Algorithm 3."""
        return np.exp(-np.log(2) / self.h_long)
    
    @property
    def beta_short(self) -> float:
        """EWMA decay parameter for short MA in Algorithm 3."""
        return np.exp(-np.log(2) / self.h_short)


class EWMAVolatilityEstimator:
    """
    Normalized EWMA volatility estimator.
    
    Implements the formula from the paper:
    sigma_hat_k^2 = [(1-beta)/(1-beta^k)] * sum_{j=1}^{k} beta^{k-j} * x_j^2
    
    Uses recursive update for efficiency:
    - raw_k = beta * raw_{k-1} + (1-beta) * x_k^2
    - bpow_k = beta * bpow_{k-1}
    - sigma_hat_k = sqrt(raw_k / (1 - bpow_k))
    """
    
    def __init__(self, beta: float):
        """
        Initialize EWMA volatility estimator.
        
        Parameters
        ----------
        beta : float
            EWMA decay parameter (exp(-log(2)/halflife))
        """
        self.beta = beta
        self.raw = 0.0
        self.bpow = 1.0
        
    def update(self, x: float) -> float:
        """
        Update estimator with new return observation and return current volatility estimate.
        
        Parameters
        ----------
        x : float
            New return observation
            
        Returns
        -------
        float
            Current volatility estimate (daily)
        """
        # Update power of beta
        self.bpow *= self.beta
        
        # Update unnormalized EWMA of x^2
        self.raw = self.beta * self.raw + (1 - self.beta) * x**2
        
        # Compute normalized volatility estimate
        normalization = 1 - self.bpow
        
        # Guard against division by zero at k=0
        if normalization < 1e-14 or self.raw < 0:
            return 0.0
        
        sigma_hat = np.sqrt(self.raw / normalization)
        
        return sigma_hat
    
    def reset(self):
        """Reset estimator to initial state."""
        self.raw = 0.0
        self.bpow = 1.0


class EWMALevelEstimator:
    """
    EWMA level estimator for moving averages (Algorithm 3).
    
    Implements:
    MA_k = [(1-beta)/(1-beta^k)] * sum_{j=1}^{k} beta^{k-j} * R_j
    """
    
    def __init__(self, beta: float):
        """
        Initialize EWMA level estimator.
        
        Parameters
        ----------
        beta : float
            EWMA decay parameter
        """
        self.beta = beta
        self.raw = 0.0
        self.bpow = 1.0
        
    def update(self, level: float) -> float:
        """
        Update estimator with new level observation.
        
        Parameters
        ----------
        level : float
            New level observation (e.g., cumulative index value)
            
        Returns
        -------
        float
            Current EWMA level
        """
        # Update power of beta
        self.bpow *= self.beta
        
        # Update unnormalized EWMA
        self.raw = self.beta * self.raw + (1 - self.beta) * level
        
        # Compute normalized EWMA
        normalization = 1 - self.bpow
        
        if normalization < 1e-14:
            return level
        
        ma = self.raw / normalization
        
        return ma
    
    def reset(self):
        """Reset estimator to initial state."""
        self.raw = 0.0
        self.bpow = 1.0


class StrategyState:
    """State variables for a single volatility-targeting strategy."""
    
    def __init__(self, params: StrategyParameters):
        """
        Initialize strategy state.
        
        Parameters
        ----------
        params : StrategyParameters
            Strategy parameters
        """
        self.params = params
        
        # Portfolio weights
        self.w = 1.0  # Initial risky weight
        self.c = 0.0  # Initial cash weight
        
        # Cumulative index value
        self.R_ind = 1.0
        
        # Index volatility estimator
        self.vol_estimator = EWMAVolatilityEstimator(params.beta)
        
        # Controller state (Algorithms 2 and 3)
        self.kappa = 0.0
        self.kappa_lev = 0.0
        
        # Moving averages for Algorithm 3
        self.ma_long = EWMALevelEstimator(params.beta_long)
        self.ma_short = EWMALevelEstimator(params.beta_short)
        
        # Current MA values
        self.ma_long_val = 1.0
        self.ma_short_val = 1.0


def run_ivv_buyhold(
    r_k: np.ndarray,
    r_k_rf: np.ndarray,
    params: StrategyParameters
) -> Dict[str, Any]:
    """
    Run IVV buy-and-hold strategy (baseline).
    
    Parameters
    ----------
    r_k : np.ndarray
        IVV returns
    r_k_rf : np.ndarray
        Risk-free returns
    params : StrategyParameters
        Strategy parameters
        
    Returns
    -------
    Dict[str, Any]
        Results including cumulative returns, weights, and volatility estimates
    """
    K = len(r_k)
    
    # Output arrays
    R_ind = np.ones(K + 1)
    r_ind = np.zeros(K)
    w = np.ones(K + 1)
    c = np.zeros(K + 1)
    sigma_hat_ind = np.zeros(K)
    
    # Volatility estimator
    vol_estimator = EWMAVolatilityEstimator(params.beta)
    
    # Main loop
    for k in range(K):
        # (A) Compute index return
        r_ind[k] = w[k] * r_k[k] + c[k] * r_k_rf[k]
        
        # (B) Update cumulative index value
        R_ind[k + 1] = R_ind[k] * (1 + r_ind[k])
        
        # (C) Update index volatility estimate
        sigma_hat_ind[k] = vol_estimator.update(r_ind[k])
        
        # (D) Set next weights (always 1, 0 for buy-and-hold)
        w[k + 1] = 1.0
        c[k + 1] = 0.0
    
    return {
        'R_ind': R_ind,
        'r_ind': r_ind,
        'w': w,
        'c': c,
        'sigma_hat_ind': sigma_hat_ind
    }


def run_algorithm1_openloop(
    r_k: np.ndarray,
    r_k_rf: np.ndarray,
    sigma_hat_k: np.ndarray,
    params: StrategyParameters
) -> Dict[str, Any]:
    """
    Run Algorithm 1: Open-loop volatility targeting.
    
    Weight formula: w_k = min(sigma_tar / sigma_hat_k, L)
    
    Parameters
    ----------
    r_k : np.ndarray
        IVV returns
    r_k_rf : np.ndarray
        Risk-free returns
    sigma_hat_k : np.ndarray
        Risky asset volatility estimates (precomputed)
    params : StrategyParameters
        Strategy parameters
        
    Returns
    -------
    Dict[str, Any]
        Results including cumulative returns, weights, and volatility estimates
    """
    K = len(r_k)
    
    # Output arrays
    R_ind = np.ones(K + 1)
    r_ind = np.zeros(K)
    w = np.ones(K + 1)
    c = np.zeros(K + 1)
    sigma_hat_ind = np.zeros(K)
    
    # Volatility estimator
    vol_estimator = EWMAVolatilityEstimator(params.beta)
    
    # Main loop
    for k in range(K):
        # (A) Compute index return using previous weights
        r_ind[k] = w[k] * r_k[k] + c[k] * r_k_rf[k]
        
        # (B) Update cumulative index value
        R_ind[k + 1] = R_ind[k] * (1 + r_ind[k])
        
        # (C) Update index volatility estimate
        sigma_hat_ind[k] = vol_estimator.update(r_ind[k])
        
        # (D) Compute new weights (open-loop)
        if sigma_hat_k[k] < 1e-10:
            w[k + 1] = params.L
        else:
            w[k + 1] = min(params.sigma_tar / sigma_hat_k[k], params.L)
        
        # Enforce non-negativity
        w[k + 1] = max(w[k + 1], 0.0)
        c[k + 1] = 1.0 - w[k + 1]
    
    return {
        'R_ind': R_ind,
        'r_ind': r_ind,
        'w': w,
        'c': c,
        'sigma_hat_ind': sigma_hat_ind
    }


def run_algorithm2_volcontrol(
    r_k: np.ndarray,
    r_k_rf: np.ndarray,
    sigma_hat_k: np.ndarray,
    params: StrategyParameters
) -> Dict[str, Any]:
    """
    Run Algorithm 2: Closed-loop proportional feedback volatility control.
    
    Controller formula:
    - e_k = log(sigma_hat_k_ind / sigma_tar)
    - raw_kappa = -g * e_k
    - clipped = clip(raw_kappa, kappa_min, kappa_max)
    - kappa_k = (1 - theta) * clipped + theta * kappa_{k-1}
    - w_k = min(exp(kappa_k) * sigma_tar / sigma_hat_k, L)
    
    Parameters
    ----------
    r_k : np.ndarray
        IVV returns
    r_k_rf : np.ndarray
        Risk-free returns
    sigma_hat_k : np.ndarray
        Risky asset volatility estimates (precomputed)
    params : StrategyParameters
        Strategy parameters
        
    Returns
    -------
    Dict[str, Any]
        Results including cumulative returns, weights, volatility estimates, and controller states
    """
    K = len(r_k)
    
    # Output arrays
    R_ind = np.ones(K + 1)
    r_ind = np.zeros(K)
    w = np.ones(K + 1)
    c = np.zeros(K + 1)
    sigma_hat_ind = np.zeros(K)
    kappa = np.zeros(K + 1)
    
    # Volatility estimator
    vol_estimator = EWMAVolatilityEstimator(params.beta)
    
    # Main loop
    for k in range(K):
        # (A) Compute index return using previous weights
        r_ind[k] = w[k] * r_k[k] + c[k] * r_k_rf[k]
        
        # (B) Update cumulative index value
        R_ind[k + 1] = R_ind[k] * (1 + r_ind[k])
        
        # (C) Update index volatility estimate
        sigma_hat_ind[k] = vol_estimator.update(r_ind[k])
        
        # (D) Compute new weights
        if k < params.engagement_delay:
            # Engagement delay: use open-loop
            if sigma_hat_k[k] < 1e-10:
                w[k + 1] = params.L
            else:
                w[k + 1] = min(params.sigma_tar / sigma_hat_k[k], params.L)
            kappa[k + 1] = 0.0
        else:
            # Closed-loop controller
            if sigma_hat_ind[k] < 1e-10:
                e_k = 0.0
            else:
                e_k = np.log(sigma_hat_ind[k] / params.sigma_tar)
            
            raw_kappa = -params.g * e_k
            clipped = np.clip(raw_kappa, params.kappa_min, params.kappa_max)
            kappa[k + 1] = (1 - params.theta) * clipped + params.theta * kappa[k]
            
            if sigma_hat_k[k] < 1e-10:
                w[k + 1] = params.L
            else:
                w[k + 1] = min(np.exp(kappa[k + 1]) * params.sigma_tar / sigma_hat_k[k], params.L)
        
        # Enforce non-negativity
        w[k + 1] = max(w[k + 1], 0.0)
        c[k + 1] = 1.0 - w[k + 1]
    
    return {
        'R_ind': R_ind,
        'r_ind': r_ind,
        'w': w,
        'c': c,
        'sigma_hat_ind': sigma_hat_ind,
        'kappa': kappa
    }


def run_algorithm3_levcontrol(
    r_k: np.ndarray,
    r_k_rf: np.ndarray,
    sigma_hat_k: np.ndarray,
    params: StrategyParameters
) -> Dict[str, Any]:
    """
    Run Algorithm 3: Volatility + leverage control.
    
    Extends Algorithm 2 with leverage throttling:
    - kappa_k_lev = clip(-g_ell * log(MA_long / MA_short), kappa_min_lev, 0)
    - lev_cap = exp(kappa_k_lev) * L
    - w_k = min(vol_weight, lev_cap)
    
    Parameters
    ----------
    r_k : np.ndarray
        IVV returns
    r_k_rf : np.ndarray
        Risk-free returns
    sigma_hat_k : np.ndarray
        Risky asset volatility estimates (precomputed)
    params : StrategyParameters
        Strategy parameters
        
    Returns
    -------
    Dict[str, Any]
        Results including cumulative returns, weights, volatility estimates, and controller states
    """
    K = len(r_k)
    
    # Output arrays
    R_ind = np.ones(K + 1)
    r_ind = np.zeros(K)
    w = np.ones(K + 1)
    c = np.zeros(K + 1)
    sigma_hat_ind = np.zeros(K)
    kappa = np.zeros(K + 1)
    kappa_lev = np.zeros(K + 1)
    ma_long_vals = np.ones(K + 1)
    ma_short_vals = np.ones(K + 1)
    
    # Estimators
    vol_estimator = EWMAVolatilityEstimator(params.beta)
    ma_long = EWMALevelEstimator(params.beta_long)
    ma_short = EWMALevelEstimator(params.beta_short)
    
    # Main loop
    for k in range(K):
        # (A) Compute index return using previous weights
        r_ind[k] = w[k] * r_k[k] + c[k] * r_k_rf[k]
        
        # (B) Update cumulative index value
        R_ind[k + 1] = R_ind[k] * (1 + r_ind[k])
        
        # (C) Update index volatility estimate
        sigma_hat_ind[k] = vol_estimator.update(r_ind[k])
        
        # (D) Update moving averages
        ma_long_vals[k + 1] = ma_long.update(R_ind[k + 1])
        ma_short_vals[k + 1] = ma_short.update(R_ind[k + 1])
        
        # (E) Compute new weights
        if k < params.engagement_delay:
            # Engagement delay: use open-loop
            if sigma_hat_k[k] < 1e-10:
                w[k + 1] = params.L
            else:
                w[k + 1] = min(params.sigma_tar / sigma_hat_k[k], params.L)
            kappa[k + 1] = 0.0
            kappa_lev[k + 1] = 0.0
        else:
            # Volatility controller
            if sigma_hat_ind[k] < 1e-10:
                e_k = 0.0
            else:
                e_k = np.log(sigma_hat_ind[k] / params.sigma_tar)
            
            raw_kappa = -params.g * e_k
            clipped = np.clip(raw_kappa, params.kappa_min, params.kappa_max)
            kappa[k + 1] = (1 - params.theta) * clipped + params.theta * kappa[k]
            
            # Leverage controller
            if ma_short_vals[k + 1] < 1e-10:
                kappa_lev[k + 1] = 0.0
            else:
                kappa_lev[k + 1] = np.clip(
                    -params.g_ell * np.log(ma_long_vals[k + 1] / ma_short_vals[k + 1]),
                    params.kappa_min_lev,
                    0.0
                )
            
            # Compute weight with both controllers
            if sigma_hat_k[k] < 1e-10:
                vol_weight = params.L
            else:
                vol_weight = np.exp(kappa[k + 1]) * params.sigma_tar / sigma_hat_k[k]
            
            lev_cap = np.exp(kappa_lev[k + 1]) * params.L
            w[k + 1] = min(vol_weight, lev_cap)
        
        # Enforce non-negativity
        w[k + 1] = max(w[k + 1], 0.0)
        c[k + 1] = 1.0 - w[k + 1]
    
    return {
        'R_ind': R_ind,
        'r_ind': r_ind,
        'w': w,
        'c': c,
        'sigma_hat_ind': sigma_hat_ind,
        'kappa': kappa,
        'kappa_lev': kappa_lev,
        'ma_long': ma_long_vals,
        'ma_short': ma_short_vals
    }


def compute_risky_volatility(r_k: np.ndarray, params: StrategyParameters) -> np.ndarray:
    """
    Compute EWMA volatility estimates for the risky asset (IVV).
    
    This is used by all algorithms and computed once upfront.
    
    Parameters
    ----------
    r_k : np.ndarray
        IVV returns
    params : StrategyParameters
        Strategy parameters
        
    Returns
    -------
    np.ndarray
        EWMA volatility estimates for each time step
    """
    K = len(r_k)
    sigma_hat_k = np.zeros(K)
    
    vol_estimator = EWMAVolatilityEstimator(params.beta)
    
    for k in range(K):
        sigma_hat_k[k] = vol_estimator.update(r_k[k])
    
    return sigma_hat_k
