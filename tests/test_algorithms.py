"""
Tests for algorithm implementations.

Validates:
- EWMA volatility estimator correctness
- EWMA level estimator correctness
- Algorithm weight computations
- Controller state updates
"""

import numpy as np
import pytest
from src.algorithms import (
    StrategyParameters,
    EWMAVolatilityEstimator,
    EWMALevelEstimator,
    compute_risky_volatility,
    run_ivv_buyhold,
    run_algorithm1_openloop,
    run_algorithm2_volcontrol,
    run_algorithm3_levcontrol
)


class TestEWMAVolatilityEstimator:
    """Test EWMA volatility estimator."""
    
    def test_initialization(self):
        """Test estimator initializes correctly."""
        beta = 0.99
        estimator = EWMAVolatilityEstimator(beta)
        
        assert estimator.beta == beta
        assert estimator.raw == 0.0
        assert estimator.bpow == 1.0
    
    def test_single_update(self):
        """Test single update produces reasonable estimate."""
        params = StrategyParameters()
        estimator = EWMAVolatilityEstimator(params.beta)
        
        x = 0.01  # 1% return
        sigma_hat = estimator.update(x)
        
        # After first update, estimate should be close to |x|
        assert sigma_hat > 0
        assert sigma_hat < 0.02  # Should be reasonable
    
    def test_zero_mean_constant_vol(self):
        """Test estimator converges to true volatility for i.i.d. normal data."""
        np.random.seed(42)
        
        true_vol = 0.01  # 1% daily volatility
        n_samples = 1000
        
        params = StrategyParameters()
        estimator = EWMAVolatilityEstimator(params.beta)
        
        # Generate returns
        returns = np.random.normal(0, true_vol, n_samples)
        
        # Apply estimator
        for r in returns:
            sigma_hat = estimator.update(r)
        
        # Final estimate should be close to true volatility
        # Allow 20% tolerance due to finite sample
        assert abs(sigma_hat - true_vol) / true_vol < 0.2
    
    def test_reset(self):
        """Test reset returns estimator to initial state."""
        params = StrategyParameters()
        estimator = EWMAVolatilityEstimator(params.beta)
        
        # Update a few times
        for _ in range(10):
            estimator.update(0.01)
        
        # Reset
        estimator.reset()
        
        assert estimator.raw == 0.0
        assert estimator.bpow == 1.0


class TestEWMALevelEstimator:
    """Test EWMA level estimator."""
    
    def test_constant_level(self):
        """Test estimator tracks constant level."""
        beta = 0.99
        estimator = EWMALevelEstimator(beta)
        
        constant_level = 5.0
        
        # Feed constant level
        for _ in range(200):
            ma = estimator.update(constant_level)
        
        # Should converge to the constant
        assert abs(ma - constant_level) < 0.01
    
    def test_trending_level(self):
        """Test estimator follows trend."""
        params = StrategyParameters()
        estimator = EWMALevelEstimator(params.beta_long)
        
        # Increasing levels
        levels = np.linspace(1.0, 2.0, 100)
        
        ma_values = []
        for level in levels:
            ma = estimator.update(level)
            ma_values.append(ma)
        
        # MA should be increasing
        assert ma_values[-1] > ma_values[0]
        # MA should lag the actual level
        assert ma_values[-1] < levels[-1]


class TestStrategyParameters:
    """Test strategy parameters."""
    
    def test_default_parameters(self):
        """Test default parameter values match paper specification."""
        params = StrategyParameters()
        
        assert params.sigma_tar == 0.15 / np.sqrt(252)
        assert params.L == 1.5
        assert params.h == 126
        assert params.g == 50.0
        assert params.kappa_min == -1.0
        assert params.kappa_max == 1.0
        assert params.theta == 0.5
        assert params.g_ell == 20.0
        assert params.kappa_min_lev == -2.0
        assert params.h_long == 126
        assert params.h_short == 42
        assert params.engagement_delay == 10
    
    def test_beta_computation(self):
        """Test beta is computed correctly from halflife."""
        params = StrategyParameters()
        
        expected_beta = np.exp(-np.log(2) / 126)
        assert abs(params.beta - expected_beta) < 1e-10
        
        expected_beta_long = np.exp(-np.log(2) / 126)
        assert abs(params.beta_long - expected_beta_long) < 1e-10
        
        expected_beta_short = np.exp(-np.log(2) / 42)
        assert abs(params.beta_short - expected_beta_short) < 1e-10


class TestRiskyVolatilityComputation:
    """Test risky asset volatility computation."""
    
    def test_output_shape(self):
        """Test output has correct shape."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0, 0.01, K)
        
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        assert len(sigma_hat_k) == K
    
    def test_non_negative(self):
        """Test all volatility estimates are non-negative."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0, 0.01, K)
        
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        assert np.all(sigma_hat_k >= 0)


class TestIVVBuyHold:
    """Test IVV buy-and-hold strategy."""
    
    def test_weights_constant(self):
        """Test weights remain constant at (1, 0)."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        
        results = run_ivv_buyhold(r_k, r_k_rf, params)
        
        # All risky weights should be 1
        assert np.all(results['w'] == 1.0)
        # All cash weights should be 0
        assert np.all(results['c'] == 0.0)
    
    def test_returns_equal_risky(self):
        """Test index returns equal risky asset returns."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        
        results = run_ivv_buyhold(r_k, r_k_rf, params)
        
        # Index returns should equal risky returns (w=1, c=0)
        assert np.allclose(results['r_ind'], r_k)
    
    def test_cumulative_return_positive(self):
        """Test cumulative return stays positive with positive returns."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.full(K, 0.001)  # Constant positive returns
        r_k_rf = np.full(K, 0.0001)
        
        results = run_ivv_buyhold(r_k, r_k_rf, params)
        
        # All cumulative returns should be positive and increasing
        assert np.all(results['R_ind'] > 0)
        assert results['R_ind'][-1] > results['R_ind'][0]


class TestAlgorithm1OpenLoop:
    """Test Algorithm 1 (open-loop volatility targeting)."""
    
    def test_weight_bounds(self):
        """Test weights are bounded by leverage limit."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm1_openloop(r_k, r_k_rf, sigma_hat_k, params)
        
        # Weights should be non-negative
        assert np.all(results['w'] >= 0)
        # Weights should not exceed leverage limit
        assert np.all(results['w'] <= params.L + 1e-10)
    
    def test_weight_sum_to_one(self):
        """Test risky + cash weights sum to 1."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm1_openloop(r_k, r_k_rf, sigma_hat_k, params)
        
        # w + c should equal 1 (fully invested)
        total_weight = results['w'] + results['c']
        assert np.allclose(total_weight, 1.0)
    
    def test_low_vol_increases_weight(self):
        """Test that low volatility increases weight toward leverage limit."""
        params = StrategyParameters()
        
        # Create scenario with decreasing volatility
        K = 100
        r_k = np.random.normal(0, 0.005, K)  # Low volatility
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm1_openloop(r_k, r_k_rf, sigma_hat_k, params)
        
        # With low vol, weight should approach leverage limit
        mean_weight = np.mean(results['w'][50:])  # After warm-up
        assert mean_weight > 1.0  # Should be leveraged


class TestAlgorithm2VolControl:
    """Test Algorithm 2 (volatility control)."""
    
    def test_engagement_delay(self):
        """Test controller is not engaged during delay period."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm2_volcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # Kappa should be zero during engagement delay
        assert np.all(results['kappa'][:params.engagement_delay + 1] == 0)
    
    def test_kappa_bounded(self):
        """Test controller state is bounded by clip limits."""
        params = StrategyParameters()
        
        K = 500
        # Create high volatility to test clipping
        r_k = np.random.normal(0, 0.03, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm2_volcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # Kappa should be within bounds
        assert np.all(results['kappa'] >= params.kappa_min - 1e-10)
        assert np.all(results['kappa'] <= params.kappa_max + 1e-10)
    
    def test_weight_bounds(self):
        """Test weights are bounded."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm2_volcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # Weights should be non-negative and bounded by L
        assert np.all(results['w'] >= 0)
        assert np.all(results['w'] <= params.L + 1e-10)


class TestAlgorithm3LevControl:
    """Test Algorithm 3 (volatility + leverage control)."""
    
    def test_has_both_controllers(self):
        """Test both kappa and kappa_lev are computed."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm3_levcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        assert 'kappa' in results
        assert 'kappa_lev' in results
        assert 'ma_long' in results
        assert 'ma_short' in results
    
    def test_kappa_lev_bounded(self):
        """Test leverage controller is bounded."""
        params = StrategyParameters()
        
        K = 500
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm3_levcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # kappa_lev should be in [kappa_min_lev, 0]
        assert np.all(results['kappa_lev'] >= params.kappa_min_lev - 1e-10)
        assert np.all(results['kappa_lev'] <= 1e-10)  # Upper bound is 0
    
    def test_moving_averages_positive(self):
        """Test moving averages remain positive."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm3_levcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # MAs should be positive (index value starts at 1)
        assert np.all(results['ma_long'] > 0)
        assert np.all(results['ma_short'] > 0)
    
    def test_weight_bounds(self):
        """Test weights are bounded."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        results = run_algorithm3_levcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # Weights should be non-negative and bounded by L
        assert np.all(results['w'] >= 0)
        assert np.all(results['w'] <= params.L + 1e-10)


class TestCrossStrategyConsistency:
    """Test consistency across strategies."""
    
    def test_same_initial_conditions(self):
        """Test all strategies start with same initial conditions."""
        params = StrategyParameters()
        
        K = 100
        r_k = np.random.normal(0.0005, 0.01, K)
        r_k_rf = np.full(K, 0.0001)
        sigma_hat_k = compute_risky_volatility(r_k, params)
        
        ivv_results = run_ivv_buyhold(r_k, r_k_rf, params)
        alg1_results = run_algorithm1_openloop(r_k, r_k_rf, sigma_hat_k, params)
        alg2_results = run_algorithm2_volcontrol(r_k, r_k_rf, sigma_hat_k, params)
        alg3_results = run_algorithm3_levcontrol(r_k, r_k_rf, sigma_hat_k, params)
        
        # All should start at R_ind = 1
        assert ivv_results['R_ind'][0] == 1.0
        assert alg1_results['R_ind'][0] == 1.0
        assert alg2_results['R_ind'][0] == 1.0
        assert alg3_results['R_ind'][0] == 1.0
        
        # All should start with w=1, c=0
        assert ivv_results['w'][0] == 1.0
        assert alg1_results['w'][0] == 1.0
        assert alg2_results['w'][0] == 1.0
        assert alg3_results['w'][0] == 1.0
