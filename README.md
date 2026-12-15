# Empirical Comparison of Four Volatility-Targeting Strategies

This repository implements a comprehensive empirical study comparing four volatility-targeting strategies applied to the IVV ETF (S&P 500) from 2000 to 2025.

## Overview

The study compares:
1. **IVV Buy-and-Hold**: Baseline strategy with no volatility control
2. **Algorithm 1 (Open-Loop)**: Volatility targeting using forward-looking EWMA estimates
3. **Algorithm 2 (Volatility Control)**: Closed-loop proportional feedback controller
4. **Algorithm 3 (Leverage Control)**: Volatility control with leverage throttling

## Experiments

### Experiment 1: Strategy Comparison
- Implements all four strategies with daily rebalancing
- Computes performance metrics (tracking error, returns, Sharpe ratio, drawdown)
- Reproduces Table 1 and Figure 1 from the methodology

### Experiment 2: Monte Carlo Confidence Bands
- Simulates 10,000 i.i.d. normal return paths
- Computes 10th-90th percentile confidence bands for EWMA volatility estimator
- Provides statistical context for strategy volatility tracking

## Repository Structure

```
.
├── src/
│   ├── __init__.py
│   ├── data.py              # Data fetching (IVV, Fed Funds Rate)
│   ├── algorithms.py         # Core strategy implementations
│   ├── metrics.py            # Performance metrics calculations
│   ├── monte_carlo.py        # Monte Carlo simulation
│   ├── visualization.py      # Plotting functions
│   └── experiment.py         # Main experiment runner
├── tests/
│   ├── __init__.py
│   ├── test_algorithms.py    # Algorithm tests
│   ├── test_metrics.py       # Metrics tests
│   └── test_monte_carlo.py   # Monte Carlo tests
├── results/
│   ├── RESULTS.md            # Performance metrics table
│   ├── figure1_cumulative_returns.png
│   ├── figure2_running_volatility.png
│   └── ...
├── run_experiment.py         # Main script
├── README.md
└── requirements.txt
```

## Installation

### Requirements
- Python 3.8+
- See `requirements.txt` for package dependencies

### Setup

```bash
# Clone repository
git clone https://github.com/QuantCodeAutomata/qca-empirical-comparison-of-four-volatility-targeting-.git
cd qca-empirical-comparison-of-four-volatility-targeting-

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export MASSIVE_TOKEN="your_massive_api_key"
```

## Usage

### Run All Experiments

```bash
python run_experiment.py
```

This will:
1. Fetch IVV and Fed Funds Rate data
2. Run all four strategies
3. Compute performance metrics
4. Run Monte Carlo simulation
5. Generate all plots
6. Save results to `results/` directory

### Run Tests

```bash
pytest tests/ -v
```

## Methodology

### Parameters
- **Target Volatility**: 15% annualized (0.15 / √252 daily)
- **Leverage Limit**: 1.5×
- **EWMA Halflife**: 126 trading days
- **Proportional Gain (Vol)**: 50
- **Proportional Gain (Lev)**: 20
- **Engagement Delay**: 10 days

### Data
- **IVV ETF**: Adjusted close prices from massive API (2000-06-06 to 2025-04-09)
- **Risk-Free Rate**: Daily Federal Funds Rate from FRED
- **Return Calculation**: Close-to-close total returns (dividends reinvested)
- **Risk-Free Convention**: ACT/360 (r_rf = y / 360)

### EWMA Volatility Estimator

The normalized EWMA estimator is implemented as:

```
σ̂_k² = [(1-β)/(1-β^k)] × Σ_{j=1}^k β^{k-j} × x_j²
```

With recursive update:
```
raw_k = β × raw_{k-1} + (1-β) × x_k²
bpow_k = β^k
σ̂_k = √(raw_k / (1 - bpow_k))
```

where β = exp(-ln(2) / halflife).

### Algorithm Descriptions

#### Algorithm 1: Open-Loop
```
w_k = min(σ_tar / σ̂_k, L)
```

#### Algorithm 2: Volatility Control
```
e_k = ln(σ̂_k^{ind} / σ_tar)
κ_k^{raw} = -g × e_k
κ_k^{clip} = clip(κ_k^{raw}, κ_min, κ_max)
κ_k = (1 - θ) × κ_k^{clip} + θ × κ_{k-1}
w_k = min(exp(κ_k) × σ_tar / σ̂_k, L)
```

#### Algorithm 3: Volatility + Leverage Control
```
κ_k^{lev} = clip(-g_ℓ × ln(MA_long / MA_short), κ_min^{lev}, 0)
lev_cap = exp(κ_k^{lev}) × L
w_k = min(vol_weight, lev_cap)
```

## Results

See `results/RESULTS.md` for detailed performance metrics.

### Expected Findings

1. **Volatility Tracking**: Closed-loop (Alg 2) achieves materially lower tracking error than open-loop (Alg 1)
2. **Risk-Adjusted Returns**: Alg 3 achieves highest Sharpe ratio
3. **Drawdown Reduction**: Alg 3 reduces maximum drawdown relative to Alg 2
4. **Monte Carlo Bands**: Show natural EWMA estimator variability provides context for strategy performance

## Testing

The test suite validates:
- ✅ EWMA estimator mathematical correctness
- ✅ Controller state updates and bounds
- ✅ Portfolio weight calculations and constraints
- ✅ Performance metric computations
- ✅ Monte Carlo statistical properties
- ✅ Edge cases and numerical stability

## Implementation Notes

### Custom Implementations
All algorithms are implemented from scratch following the paper methodology:
- EWMA volatility estimator with normalization
- Proportional feedback controllers
- Moving average estimators
- No standard library substitutions

### Code Quality
- Type hints for all functions
- Comprehensive docstrings
- Inline comments for complex math
- Descriptive variable names matching paper terminology
- Proper error handling

### Data Integrity
- Forward-fill alignment for Fed Funds Rate
- ACT/360 convention for risk-free rate
- Total return calculation (dividends reinvested)
- Master calendar: IVV trading days

## References

This implementation follows the methodology described in the experiment specification exactly, with no deviations.

## License

MIT License

## Contact

For questions or issues, please open an issue on GitHub.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
