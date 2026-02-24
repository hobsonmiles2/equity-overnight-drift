# Quick Start Guide - Overnight Drift Equities

## What is This Project?

This is a **cloned and adapted version** of your original `overnight_drift` project that:
- Uses **individual S&P 500 equities** instead of 40 ETFs
- Pulls data from your **datalake** (survivorship-bias-free!)
- Implements **strict walk-forward validation** (no look-ahead bias)
- Adds **realistic transaction costs** and portfolio constraints

## Getting Started

### Step 1: Review the Documentation

Read these files in order:
1. [README.md](README.md) - Overview and key differences from original
2. [CONFIGURATION.md](CONFIGURATION.md) - Detailed settings and rationale
3. This file (QUICKSTART.md) - How to run the analysis

### Step 2: Run Phase 1 - Data Acquisition

Open and run these notebooks in order:

```
notebooks/phase1_validation/00a_data_acquisition_equities.ipynb
notebooks/phase1_validation/00b_data_acquisition_fred.ipynb
notebooks/phase1_validation/00c_data_merge_and_features.ipynb
```

**What happens:**
- 00a: Loads top 100 S&P 500 stocks from your datalake (point-in-time, no survivorship bias)
- 00b: Downloads 27 macro indicators from FRED (same as ETF version)
- 00c: Engineers features (market-relative returns, sector spillovers, lags)

**Output:**
- `data/raw/all_equities_raw.parquet` (~450K observations)
- `data/processed/features_complete.parquet` (with all 215+ features)

### Step 3: Run Phases 2-6 - Modeling

These are mostly the same as the ETF version. Run in order:

```
notebooks/phase2_regime_detection/*.ipynb
notebooks/phase3_var_models/*.ipynb
notebooks/phase4_garch/*.ipynb
notebooks/phase5_quantile_regression/*.ipynb
notebooks/phase6_ml_aggregation/01_lgbm.ipynb
```

**What happens:**
- Regime detection using spillover index
- VAR models for cross-asset dynamics
- GARCH volatility forecasts
- Quantile regression for tail behavior
- LightGBM aggregates all signals

**Note:** You may need to adjust some parameters for individual equities (more noise than ETFs).

### Step 4: Run Phase 7 - Portfolio Construction

```
notebooks/phase7_portfolio/portfolio_construction.ipynb
```

**Critical changes from ETF version:**
- Max 1% per stock (vs 2.5% equal-weight)
- Max 15% per sector
- Max 20% daily turnover
- Transaction costs: 15bps per trade

### Step 5: Run Phase 8 - Walk-Forward Backtest

```
notebooks/phase8_backtest/01_walk_forward_backtest.ipynb
```

**Walk-forward strategy:**
- Train on 5 years → Test on 1 year → Roll forward
- Retrain model annually
- Strict time-series split (no data leakage)
- Reports OOS performance by year

**Output:**
- `results/backtest_summary.csv`
- `results/equity_curve.png`
- `results/feature_importance.csv`
- Annual OOS returns and Sharpe ratios

## Key Differences from Original Project

### Data Source
| Original | This Project |
|----------|--------------|
| 40 ETFs via yfinance | Top 100 S&P 500 from datalake |
| No survivorship bias concern | Point-in-time constituents |
| 175K observations | 450K observations |

### Universe
| Original | This Project |
|----------|--------------|
| Fixed 40 assets | Top 100 by market cap (rebalanced monthly) |
| Diversified asset classes | Single asset class (equities) |
| Equal-weight 2.5% each | Variable weights 0.2-1% per stock |

### Features
| Original | This Project |
|----------|--------------|
| 40×3 = 120 cross-asset features | 11 sectors×3 = 33 sector features |
| No market-relative features | Stock - SPY market-relative returns |
| No beta adjustment | Beta-adjusted overnight returns |

### Portfolio Constraints
| Original | This Project |
|----------|--------------|
| No position limits | Max 1% per stock |
| No sector limits | Max 15% per sector |
| No turnover limit | Max 20% daily turnover |
| Zero transaction costs | 15bps per trade (10 slip + 5 comm) |

### Validation
| Original | This Project |
|----------|--------------|
| Single train/test split | Walk-forward 5-year rolling |
| One OOS period | 13 OOS test periods |
| Less rigorous | Industry-standard validation |

## Expected Results

### Original ETF Version (2007-2024)
- SPY: 7.28% annual (Sharpe: 0.61)
- QQQ: 10.54% annual (Sharpe: 0.82)
- IWM: 11.36% annual (Sharpe: 0.80)

### Target for This Project
- **Base Case:** 8-10% annual (Sharpe: 0.8-1.0)
- **Optimistic:** 12-15% annual (Sharpe: 1.2-1.5) if cross-sectional signals work
- **Pessimistic:** 5-7% annual (Sharpe: 0.5-0.7) if noise overwhelms signal

### Transaction Cost Impact
- 15bps × 20% turnover = 3bps/day = 7.6% annual drag
- Higher turnover = significantly lower net returns
- Position sizing and constraints critical to manage costs

## Critical Success Factors

✅ **Survivorship bias eliminated:** Point-in-time datalake data
✅ **Look-ahead bias eliminated:** Walk-forward validation
✅ **Realistic costs modeled:** 15bps per trade
✅ **Risk management:** Position and sector limits
✅ **Diversification:** 100 stocks vs 3-40 ETFs

## Common Pitfalls to Avoid

❌ **Don't skip Phase 1c (features):** Market-relative features are critical for equities
❌ **Don't ignore transaction costs:** 15bps may seem small but compounds quickly
❌ **Don't overfit on training data:** Trust the walk-forward OOS results only
❌ **Don't remove position limits:** Individual stocks can blow up
❌ **Don't use all 100 stocks if signal weak:** Better to focus on top 50 high-confidence names

## Troubleshooting

### Issue: "Datalake module not found"
```python
# Add to top of notebook
import sys
sys.path.append(r'C:\Users\hobso\datalake\src')
```

### Issue: "Too many features, model overfitting"
- Reduce `MAX_FEATURES` in Phase 6 (try 30 instead of 50)
- Increase LightGBM regularization (`min_child_samples`, `min_gain_to_split`)

### Issue: "High turnover eating into returns"
- Increase `MIN_POSITION_SIZE` to 0.5% (reduces number of positions)
- Add turnover penalty to objective function
- Only trade when signal strength exceeds threshold

### Issue: "Poor OOS performance"
- Check feature importance: Are top features lagged properly?
- Verify no data leakage in feature engineering
- Compare to equal-weight overnight benchmark
- May need longer training window (7 years instead of 5)

## Next Steps After Initial Run

1. **Analyze feature importance:** Which features drive OOS performance?
2. **Compare to benchmarks:** How much alpha vs SPY overnight?
3. **Check consistency:** Performance by year, sector, market cap decile
4. **Sensitivity analysis:** How sensitive to transaction cost assumptions?
5. **Refinement:** Adjust universe size, features, or constraints based on results

## Questions?

Review the original ETF project for methodology details:
- Location: `C:\Users\hobso\Final_Projects\overnight_drift`
- Key notebooks show the econometric modeling approach

Compare results between ETF and equity versions to understand:
- Does overnight drift persist in individual stocks?
- What's the value of cross-sectional features?
- Optimal balance between signal quality and transaction costs

## Success Criteria

Your project is successful if:
1. ✅ Sharpe ratio > 0.8 out-of-sample (after costs)
2. ✅ Positive returns in 60%+ of test years
3. ✅ Max drawdown < 30%
4. ✅ Consistent feature importance across walks
5. ✅ Outperforms equal-weight overnight benchmark

Good luck! 🚀
