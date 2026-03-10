"""
Tests for Monte Carlo simulation.

Validates:
- Band generation with correct dimensions
- Percentile computations
- Steady-state statistics
- Band properties (median near target, reasonable width)
"""

import numpy as np
import pytest
from src.monte_carlo import (
    simulate_monte_carlo_bands,
    compute_steady_state_statistics
)
from src.algorithms import StrategyParameters


class TestMonteCarloBands:
    """Test Monte Carlo confidence band generation."""
    
    def test_output_shapes(self):
        """Test output arrays have correct shapes."""
        params = StrategyParameters()
        K_empirical = 100
        
        median, lower, upper = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50
        )
        
        assert len(median) == K_empirical
        assert len(lower) == K_empirical
        assert len(upper) == K_empirical
    
    def test_band_ordering(self):
        """Test lower <= median <= upper."""
        params = StrategyParameters()
        K_empirical = 100
        
        median, lower, upper = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50
        )
        
        # At each time step, lower <= median <= upper
        assert np.all(lower <= median)
        assert np.all(median <= upper)
    
    def test_median_near_target(self):
        """Test median band is close to target volatility."""
        params = StrategyParameters()
        K_empirical = 500
        
        median, lower, upper = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=1000, n_burnin=252
        )
        
        target_annual = params.sigma_tar * np.sqrt(252)
        
        # After burn-in, median should be close to target
        # Use last half for steady-state
        median_ss = np.mean(median[K_empirical//2:])
        
        # Allow 5% tolerance
        assert abs(median_ss - target_annual) / target_annual < 0.05
    
    def test_positive_band_width(self):
        """Test band has positive width."""
        params = StrategyParameters()
        K_empirical = 100
        
        median, lower, upper = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50
        )
        
        band_width = upper - lower
        
        # Band should have positive width everywhere
        assert np.all(band_width > 0)
    
    def test_reproducibility(self):
        """Test results are reproducible with same seed."""
        params = StrategyParameters()
        K_empirical = 100
        
        median1, lower1, upper1 = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50, random_seed=42
        )
        
        median2, lower2, upper2 = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50, random_seed=42
        )
        
        assert np.allclose(median1, median2)
        assert np.allclose(lower1, lower2)
        assert np.allclose(upper1, upper2)
    
    def test_different_seeds_give_different_results(self):
        """Test different seeds produce different results."""
        params = StrategyParameters()
        K_empirical = 100
        
        median1, _, _ = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50, random_seed=42
        )
        
        median2, _, _ = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50, random_seed=123
        )
        
        # Should not be identical (with very high probability)
        assert not np.allclose(median1, median2)
    
    def test_more_simulations_tighter_band(self):
        """Test that more simulations give more stable estimates."""
        params = StrategyParameters()
        K_empirical = 200
        
        # Few simulations
        median_few, lower_few, upper_few = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=100, n_burnin=50, random_seed=42
        )
        
        # Many simulations
        median_many, lower_many, upper_many = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=5000, n_burnin=50, random_seed=42
        )
        
        # More simulations should have less variable median
        # (standard error of median decreases with more samples)
        # Use coefficient of variation as proxy
        cv_few = np.std(median_few) / np.mean(median_few)
        cv_many = np.std(median_many) / np.mean(median_many)
        
        # Many simulations should be more stable (lower CV)
        # Allow some tolerance as this is stochastic
        assert cv_many <= cv_few + 0.01


class TestSteadyStateStatistics:
    """Test steady-state statistics computation."""
    
    def test_computes_all_statistics(self):
        """Test all statistics are computed."""
        median = np.random.uniform(0.14, 0.16, 1000)
        lower = np.random.uniform(0.10, 0.14, 1000)
        upper = np.random.uniform(0.16, 0.20, 1000)
        
        stats = compute_steady_state_statistics(median, lower, upper)
        
        assert 'median' in stats
        assert 'lower_10th' in stats
        assert 'upper_90th' in stats
        assert 'band_width' in stats
    
    def test_band_width_positive(self):
        """Test band width is positive."""
        median = np.full(1000, 0.15)
        lower = np.full(1000, 0.12)
        upper = np.full(1000, 0.18)
        
        stats = compute_steady_state_statistics(median, lower, upper)
        
        assert stats['band_width'] > 0
        assert abs(stats['band_width'] - 0.06) < 1e-10
    
    def test_ordering(self):
        """Test lower <= median <= upper."""
        median = np.random.uniform(0.14, 0.16, 1000)
        lower = median - 0.02
        upper = median + 0.02
        
        stats = compute_steady_state_statistics(median, lower, upper)
        
        assert stats['lower_10th'] <= stats['median']
        assert stats['median'] <= stats['upper_90th']
    
    def test_uses_last_n_steps(self):
        """Test only last n_steps are used."""
        # Create trend in data
        median = np.linspace(0.10, 0.20, 2000)
        lower = median - 0.01
        upper = median + 0.01
        
        # Use last 100 steps
        stats = compute_steady_state_statistics(median, lower, upper, n_steps=100)
        
        # Should be close to the end values (around 0.20)
        assert stats['median'] > 0.19
        assert stats['median'] < 0.21
    
    def test_short_series(self):
        """Test with series shorter than n_steps."""
        median = np.full(50, 0.15)
        lower = np.full(50, 0.13)
        upper = np.full(50, 0.17)
        
        # Request more steps than available
        stats = compute_steady_state_statistics(median, lower, upper, n_steps=1000)
        
        # Should use all available data
        assert abs(stats['median'] - 0.15) < 1e-10
        assert abs(stats['band_width'] - 0.04) < 1e-10


class TestMonteCarloProperties:
    """Test statistical properties of Monte Carlo simulation."""
    
    def test_band_width_decreases_with_longer_halflife(self):
        """Test longer halflife gives tighter bands (less noise)."""
        K_empirical = 500
        
        # Short halflife (more noise)
        params_short = StrategyParameters()
        params_short.h = 50
        
        median_short, lower_short, upper_short = simulate_monte_carlo_bands(
            params_short, K_empirical, n_simulations=1000, n_burnin=252
        )
        
        width_short = np.mean(upper_short[250:] - lower_short[250:])
        
        # Long halflife (less noise)
        params_long = StrategyParameters()
        params_long.h = 250
        
        median_long, lower_long, upper_long = simulate_monte_carlo_bands(
            params_long, K_empirical, n_simulations=1000, n_burnin=252
        )
        
        width_long = np.mean(upper_long[250:] - lower_long[250:])
        
        # Shorter halflife should have wider band (more responsive = more noise)
        assert width_short > width_long
    
    def test_percentiles_correct(self):
        """Test that percentiles are computed correctly."""
        params = StrategyParameters()
        K_empirical = 100
        n_sims = 1000
        
        median, lower, upper = simulate_monte_carlo_bands(
            params, K_empirical, n_simulations=n_sims, n_burnin=50
        )
        
        # Generate the same simulations to verify percentiles
        np.random.seed(42)
        sigma_tar = params.sigma_tar
        returns_matrix = np.random.normal(0, sigma_tar, size=(n_sims, 50 + K_empirical))
        
        # Apply EWMA manually for one time step (after burn-in)
        raw = np.zeros(n_sims)
        bpow = 1.0
        beta = params.beta
        
        # Go through burn-in
        for t in range(50):
            bpow *= beta
            raw = beta * raw + (1 - beta) * returns_matrix[:, t]**2
        
        # First post-burnin step
        bpow *= beta
        raw = beta * raw + (1 - beta) * returns_matrix[:, 50]**2
        sigma_hats = np.sqrt(raw / (1 - bpow)) * np.sqrt(252)
        
        # Check percentiles
        expected_lower = np.percentile(sigma_hats, 10)
        expected_median = np.percentile(sigma_hats, 50)
        expected_upper = np.percentile(sigma_hats, 90)
        
        # First element of band (index 0 corresponds to first post-burnin step)
        assert abs(lower[0] - expected_lower) < 1e-6
        assert abs(median[0] - expected_median) < 1e-6
        assert abs(upper[0] - expected_upper) < 1e-6
