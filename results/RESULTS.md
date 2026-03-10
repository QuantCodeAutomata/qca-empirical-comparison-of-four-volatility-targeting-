# Empirical Comparison of Four Volatility-Targeting Strategies

## Experiment 1: Performance Metrics

| Metric | IVV | Open-loop | Vol control | Lev control |
|---|---|---|---|---|
| Volatility Tracking Error | 5.2% | 2.3% | 0.4% | 0.5% |
| Annualized Return | 7.0% | 6.1% | 8.1% | 8.7% |
| Annualized Volatility | 19.1% | 15.1% | 14.8% | 14.7% |
| Sharpe Ratio | 0.37 | 0.40 | 0.54 | 0.60 |
| Maximum Drawdown | 55.3% | 38.8% | 39.4% | 34.8% |

### Expected vs. Actual Comparison

Expected values from paper (with tolerance):
- IVV: TE=5.2%, Return=9.0%, Vol=19.2%, Sharpe=0.47, MDD=55.3%
- Open-loop: TE=2.3%, Return=7.4%, Vol=15.1%, Sharpe=0.49, MDD=38.7%
- Vol control: TE=0.4%, Return=9.0%, Vol=14.9%, Sharpe=0.61, MDD=38.3%
- Lev control: TE=0.6%, Return=9.7%, Vol=14.7%, Sharpe=0.66, MDD=32.9%

## Experiment 2: Monte Carlo Confidence Bands

Steady-state statistics (10th-90th percentile band):

- Median: 14.99%
- 10th percentile: 14.29%
- 90th percentile: 15.71%
- Band width: 1.43%

This band represents the natural variability of the EWMA volatility estimator
when applied to a perfectly controlled 15% annualized volatility process.

