"""
Tests for metrics calculations.

Validates:
- Volatility tracking error computation
- Annualized return (CAGR) calculation
- Annualized volatility calculation
- Sharpe ratio calculation
- Maximum drawdown calculation
"""

import numpy as np
import pytest
from src.metrics import (
    compute_volatility_tracking_error,
    compute_annualized_return,
    compute_annualized_volatility,
    compute_sharpe_ratio,
    compute_maximum_drawdown,
    compute_all_metrics
)
from src.algorithms import StrategyParameters


class TestVolatilityTrackingError:
    """Test volatility tracking error calculation."""
    
    def test_zero_error_at_target(self):
        """Test zero tracking error when volatility exactly at target."""
        params = StrategyParameters()
        
        K = 100
        # Constant volatility at target
        sigma_hat_ind = np.full(K, params.sigma_tar)
        
        te = compute_volatility_tracking_error(sigma_hat_ind, params.sigma_tar)
        
        assert abs(te) < 1e-10
    
    def test_positive_error(self):
        """Test positive error when volatility deviates from target."""
        params = StrategyParameters()
        
        K = 100
        # Volatility 10% above target
        sigma_hat_ind = np.full(K, params.sigma_tar * 1.1)
        
        te = compute_volatility_tracking_error(sigma_hat_ind, params.sigma_tar)
        
        # Should have positive tracking error
        assert te > 0
        
        # Expected error: 10% of annual target = 0.015
        expected_error = 0.015
        assert abs(te - expected_error) < 0.001
    
    def test_non_negative(self):
        """Test tracking error is always non-negative."""
        params = StrategyParameters()
        
        K = 100
        sigma_hat_ind = np.random.uniform(0.005, 0.02, K)
        
        te = compute_volatility_tracking_error(sigma_hat_ind, params.sigma_tar)
        
        assert te >= 0


class TestAnnualizedReturn:
    """Test annualized return (CAGR) calculation."""
    
    def test_zero_return(self):
        """Test zero return when ending at same level."""
        K = 252
        R_ind = np.ones(K + 1)
        
        ann_return = compute_annualized_return(R_ind)
        
        assert abs(ann_return) < 1e-10
    
    def test_positive_return(self):
        """Test positive return calculation."""
        K = 252  # One year
        R_final = 1.10  # 10% total return
        R_ind = np.linspace(1.0, R_final, K + 1)
        
        ann_return = compute_annualized_return(R_ind)
        
        # Should be approximately 10% annualized (exactly 10% for 1 year)
        assert abs(ann_return - 0.10) < 0.001
    
    def test_multi_year_compounding(self):
        """Test compounding over multiple years."""
        K = 252 * 5  # 5 years
        R_final = 1.10 ** 5  # 10% per year for 5 years
        R_ind = np.linspace(1.0, R_final, K + 1)
        
        ann_return = compute_annualized_return(R_ind)
        
        # Should be approximately 10% annualized
        assert abs(ann_return - 0.10) < 0.01
    
    def test_negative_return(self):
        """Test negative return calculation."""
        K = 252
        R_final = 0.90  # -10% total return
        R_ind = np.linspace(1.0, R_final, K + 1)
        
        ann_return = compute_annualized_return(R_ind)
        
        # Should be approximately -10% annualized
        assert abs(ann_return - (-0.10)) < 0.001


class TestAnnualizedVolatility:
    """Test annualized volatility calculation."""
    
    def test_zero_volatility(self):
        """Test zero volatility for constant returns."""
        K = 100
        r_ind = np.zeros(K)
        
        ann_vol = compute_annualized_volatility(r_ind)
        
        assert abs(ann_vol) < 1e-10
    
    def test_known_volatility(self):
        """Test volatility calculation for known distribution."""
        np.random.seed(42)
        
        K = 10000
        daily_vol = 0.01  # 1% daily
        r_ind = np.random.normal(0, daily_vol, K)
        
        ann_vol = compute_annualized_volatility(r_ind)
        
        expected_ann_vol = daily_vol * np.sqrt(252)
        
        # Allow 5% tolerance due to sampling
        assert abs(ann_vol - expected_ann_vol) / expected_ann_vol < 0.05
    
    def test_positive_volatility(self):
        """Test volatility is always non-negative."""
        K = 100
        r_ind = np.random.normal(0, 0.01, K)
        
        ann_vol = compute_annualized_volatility(r_ind)
        
        assert ann_vol >= 0


class TestSharpeRatio:
    """Test Sharpe ratio calculation."""
    
    def test_zero_sharpe_with_zero_return(self):
        """Test Sharpe ratio is zero when return is zero."""
        ann_return = 0.0
        ann_vol = 0.15
        
        sharpe = compute_sharpe_ratio(ann_return, ann_vol)
        
        assert abs(sharpe) < 1e-10
    
    def test_positive_sharpe(self):
        """Test positive Sharpe ratio."""
        ann_return = 0.10
        ann_vol = 0.15
        
        sharpe = compute_sharpe_ratio(ann_return, ann_vol)
        
        expected_sharpe = 0.10 / 0.15
        assert abs(sharpe - expected_sharpe) < 1e-10
    
    def test_negative_sharpe(self):
        """Test negative Sharpe ratio."""
        ann_return = -0.05
        ann_vol = 0.15
        
        sharpe = compute_sharpe_ratio(ann_return, ann_vol)
        
        assert sharpe < 0
    
    def test_zero_vol_returns_zero(self):
        """Test zero volatility returns zero Sharpe."""
        ann_return = 0.10
        ann_vol = 0.0
        
        sharpe = compute_sharpe_ratio(ann_return, ann_vol)
        
        assert sharpe == 0.0


class TestMaximumDrawdown:
    """Test maximum drawdown calculation."""
    
    def test_zero_drawdown_increasing(self):
        """Test zero drawdown when always increasing."""
        K = 100
        R_ind = np.linspace(1.0, 2.0, K + 1)
        
        max_dd = compute_maximum_drawdown(R_ind)
        
        assert abs(max_dd) < 1e-10
    
    def test_known_drawdown(self):
        """Test known drawdown scenario."""
        # Start at 1, go to 2, drop to 1.5, end at 2.5
        R_ind = np.array([1.0, 2.0, 1.5, 2.5])
        
        max_dd = compute_maximum_drawdown(R_ind)
        
        # Maximum drawdown is from 2.0 to 1.5 = 25%
        expected_dd = 1.0 - 1.5 / 2.0
        assert abs(max_dd - expected_dd) < 1e-10
    
    def test_drawdown_bounded(self):
        """Test drawdown is between 0 and 1."""
        K = 100
        r_ind = np.random.normal(0.0005, 0.01, K)
        R_ind = np.cumprod(1 + r_ind)
        R_ind = np.insert(R_ind, 0, 1.0)
        
        max_dd = compute_maximum_drawdown(R_ind)
        
        assert max_dd >= 0
        assert max_dd <= 1
    
    def test_complete_loss(self):
        """Test 100% drawdown when going to zero."""
        R_ind = np.array([1.0, 2.0, 0.0])
        
        max_dd = compute_maximum_drawdown(R_ind)
        
        # Should be 100% drawdown
        assert abs(max_dd - 1.0) < 1e-10


class TestComputeAllMetrics:
    """Test integrated metrics computation."""
    
    def test_all_metrics_present(self):
        """Test all required metrics are computed."""
        params = StrategyParameters()
        
        K = 100
        r_ind = np.random.normal(0.0005, 0.01, K)
        R_ind = np.cumprod(1 + r_ind)
        R_ind = np.insert(R_ind, 0, 1.0)
        sigma_hat_ind = np.full(K, params.sigma_tar)
        
        results = {
            'R_ind': R_ind,
            'r_ind': r_ind,
            'sigma_hat_ind': sigma_hat_ind
        }
        
        metrics = compute_all_metrics(results, params.sigma_tar)
        
        required_metrics = [
            'Volatility Tracking Error',
            'Annualized Return',
            'Annualized Volatility',
            'Sharpe Ratio',
            'Maximum Drawdown'
        ]
        
        for metric in required_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
    
    def test_metrics_reasonable_values(self):
        """Test metrics have reasonable values for typical data."""
        params = StrategyParameters()
        
        K = 252 * 10  # 10 years
        r_ind = np.random.normal(0.0003, 0.01, K)  # ~7.5% annual return, ~16% vol
        R_ind = np.cumprod(1 + r_ind)
        R_ind = np.insert(R_ind, 0, 1.0)
        sigma_hat_ind = np.full(K, params.sigma_tar)
        
        results = {
            'R_ind': R_ind,
            'r_ind': r_ind,
            'sigma_hat_ind': sigma_hat_ind
        }
        
        metrics = compute_all_metrics(results, params.sigma_tar)
        
        # Tracking error should be near zero (perfect tracking)
        assert metrics['Volatility Tracking Error'] < 0.01
        
        # Annualized return should be reasonable
        assert -0.5 < metrics['Annualized Return'] < 0.5
        
        # Annualized volatility should be positive
        assert metrics['Annualized Volatility'] > 0
        
        # Sharpe ratio should be finite
        assert np.isfinite(metrics['Sharpe Ratio'])
        
        # Maximum drawdown should be between 0 and 1
        assert 0 <= metrics['Maximum Drawdown'] <= 1


class TestMetricsEdgeCases:
    """Test edge cases for metrics."""
    
    def test_single_observation(self):
        """Test metrics with minimal data."""
        params = StrategyParameters()
        
        # Single return observation
        r_ind = np.array([0.01])
        R_ind = np.array([1.0, 1.01])
        sigma_hat_ind = np.array([params.sigma_tar])
        
        results = {
            'R_ind': R_ind,
            'r_ind': r_ind,
            'sigma_hat_ind': sigma_hat_ind
        }
        
        metrics = compute_all_metrics(results, params.sigma_tar)
        
        # All metrics should be computable
        assert np.isfinite(metrics['Volatility Tracking Error'])
        assert np.isfinite(metrics['Annualized Return'])
        # Volatility with 1 observation and ddof=1 will be NaN
        # This is expected behavior
    
    def test_extreme_returns(self):
        """Test metrics handle extreme returns."""
        params = StrategyParameters()
        
        K = 100
        # Mix of extreme positive and negative returns
        r_ind = np.random.uniform(-0.05, 0.05, K)
        R_ind = np.cumprod(1 + r_ind)
        R_ind = np.insert(R_ind, 0, 1.0)
        sigma_hat_ind = np.random.uniform(0.005, 0.02, K)
        
        results = {
            'R_ind': R_ind,
            'r_ind': r_ind,
            'sigma_hat_ind': sigma_hat_ind
        }
        
        metrics = compute_all_metrics(results, params.sigma_tar)
        
        # All metrics should be finite
        for key, value in metrics.items():
            if key != 'Annualized Volatility' or K > 1:  # Skip vol check for single obs
                assert np.isfinite(value), f"{key} is not finite"
