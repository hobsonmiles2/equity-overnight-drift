# Configuration Summary - Overnight Drift Equities

## Critical Anti-Bias Controls

### 1. Survivorship Bias Prevention
- **Method:** Point-in-time S&P 500 constituents from datalake
- **File:** `C:\Users\hobso\datalake\processed\equities\sp500_constituents\sp500_constituents_daily.parquet`
- **Implementation:** `dl.get_sp500_prices(point_in_time=True)`
- **Result:** Includes delisted/acquired companies that were in S&P 500 at each date

### 2. Look-Ahead Bias Prevention
- **Market Cap Ranking:** Uses 60-day rolling average of PRIOR data only
- **Feature Engineering:** All features use expanding window or lagged data
- **Model Training:** Walk-forward validation (see below)
- **Corporate Actions:** Handled on ex-date, not announcement date

### 3. Walk-Forward Validation Strategy
```
Training Period:    5 years (1260 trading days)
Testing Period:     1 year forward (252 trading days)
Roll Frequency:     Annual (advance 1 year, retrain)
Total Walks:        ~13 walks (2007-2024)

Example Timeline:
Walk 1:  Train 2007-2011 → Test 2012
Walk 2:  Train 2008-2012 → Test 2013
Walk 3:  Train 2009-2013 → Test 2014
...
Walk 13: Train 2019-2023 → Test 2024
```

## Universe Selection

### Configuration
- **Universe Size:** Top 100 S&P 500 by market cap
- **Rebalance Frequency:** Monthly (first trading day of month)
- **Market Cap Proxy:** Close × Volume (60-day average)
- **Expected Turnover:** 3-5% per month

### Rationale
- 100 stocks balances statistical power vs computational cost
- Monthly rebalancing reduces turnover costs
- Captures ~75% of S&P 500 market cap
- Avoids illiquid small-cap names

## Feature Engineering

### Market-Relative Features (NEW)
```python
# Remove systematic market risk
stock_excess_overnight = stock_overnight - spy_overnight
stock_excess_intraday = stock_intraday - spy_intraday

# Beta-adjusted returns (rolling 252-day beta)
beta_adjusted_return = stock_overnight - (beta_252d * spy_overnight)
```

### Cross-Asset Spillovers (MODIFIED)
**Original (ETF version):** 40 assets × 3 lags = 120 features

**New (Equity version):** Sector-based aggregation
- 11 GICS sectors × 3 lags = 33 features
- Sector overnight momentum (5/20/60 day)
- Sector volatility regime indicators
- **Avoids:** 100 stocks × 3 lags = 300 features (too many!)

### Sector Features
```python
# GICS Sector Classification (11 sectors)
sectors = [
    'Energy', 'Materials', 'Industrials', 'Consumer Discretionary',
    'Consumer Staples', 'Health Care', 'Financials', 'Information Technology',
    'Communication Services', 'Utilities', 'Real Estate'
]

# For each sector:
sector_overnight_mean = mean(overnight_returns of stocks in sector)
sector_overnight_std = std(overnight_returns)
sector_momentum_5d/20d/60d = rolling mean
```

### Own-Asset Lags (SAME AS ORIGINAL)
- overnight_return_lag1, lag2, lag3, lag5, lag10, lag20
- overnight_return_ma5, ma20, ma60
- overnight_volatility_5d, 20d, 60d

### Macro Indicators (SAME AS ORIGINAL)
- 27 FRED series (rates, credit spreads, employment, etc.)
- Lag1, lag5, lag20
- Change1, change5, change20

## Portfolio Construction

### Position Constraints (NEW)
```python
# Per-stock limits
MAX_POSITION_SIZE = 0.01  # 1% max per stock (vs 2.5% equal-weight in ETF version)
MIN_POSITION_SIZE = 0.002  # 0.2% min (avoid tiny positions)

# Sector limits
MAX_SECTOR_WEIGHT = 0.15  # 15% max per sector
MIN_SECTOR_WEIGHT = 0.05  # 5% min (maintain diversification)

# Turnover
MAX_DAILY_TURNOVER = 0.20  # 20% max daily turnover
```

### Transaction Costs (NEW)
```python
# Slippage (market impact)
SLIPPAGE_BPS = 10  # 10 basis points (0.10%)
# Higher for illiquid stocks, lower for mega-caps

# Commission
COMMISSION_BPS = 5  # 5 basis points (0.05%)

# Total one-way cost
TOTAL_COST_BPS = 15  # 0.15% per trade
# Round-trip (buy + sell) = 30bps = 0.30%
```

### Position Sizing Method
```python
# Option 1: Equal-risk contribution (recommended)
position_size[i] = (1 / volatility[i]) / sum(1 / volatility)

# Option 2: Signal-weighted
position_size[i] = signal_strength[i] / sum(signal_strength)

# Apply constraints
position_size = clip(position_size, MIN_POSITION_SIZE, MAX_POSITION_SIZE)

# Enforce sector limits
for sector in sectors:
    sector_weight = sum(position_size[stocks in sector])
    if sector_weight > MAX_SECTOR_WEIGHT:
        scale down proportionally
```

## Backtesting Configuration

### Walk-Forward Setup
```python
# Training window
TRAIN_YEARS = 5
TRAIN_DAYS = 1260  # ~252 trading days/year

# Testing window
TEST_YEARS = 1
TEST_DAYS = 252

# Model retraining
RETRAIN_FREQUENCY = 'annual'  # Retrain every year

# Feature selection
FEATURE_SELECTION_METHOD = 'lgbm_importance'
MAX_FEATURES = 50  # Top 50 most important features
```

### Performance Metrics
```python
# Risk-adjusted returns
sharpe_ratio = (mean_return - risk_free_rate) / std_return
sortino_ratio = (mean_return - risk_free_rate) / downside_std
calmar_ratio = annual_return / max_drawdown

# Consistency metrics
win_rate = pct_positive_days
profit_factor = sum(gains) / abs(sum(losses))

# Risk metrics
max_drawdown = max peak-to-trough decline
var_95 = 5th percentile daily return
cvar_95 = mean of returns below var_95
```

### Benchmark Comparison
```python
# Benchmarks:
# 1. SPY buy & hold (total return)
# 2. SPY overnight only (overnight return)
# 3. Equal-weight top 100 S&P stocks
# 4. Original ETF-based overnight drift strategy

# Report:
# - Absolute returns
# - Risk-adjusted returns (Sharpe, Sortino)
# - Maximum drawdown
# - Turnover and transaction costs
# - Out-of-sample performance by year
```

## Expected Performance Changes vs ETF Version

### Original ETF Results (2007-2024)
- SPY: 7.28% annual (Sharpe: 0.61)
- QQQ: 10.54% annual (Sharpe: 0.82)
- IWM: 11.36% annual (Sharpe: 0.80)

### Expected Equity Version Results
```
Optimistic Case:
- 12-15% annual return (Sharpe: 1.2-1.5)
- Higher alpha from cross-sectional stock selection
- Lower drawdowns from better diversification (100 vs 3 assets)

Base Case:
- 8-10% annual return (Sharpe: 0.8-1.0)
- Comparable to ETF version after transaction costs
- More consistent due to diversification

Pessimistic Case:
- 5-7% annual return (Sharpe: 0.5-0.7)
- Higher noise in individual stocks
- Transaction costs eat into edge
```

### Key Success Factors
1. **Feature quality:** Market-relative and sector features must add value
2. **Position sizing:** Proper risk management prevents blow-ups
3. **Transaction costs:** Keep turnover <20% daily
4. **Model robustness:** Walk-forward validation prevents overfitting

## File Locations

### Data
- **Raw equity data:** `overnight_drift_equities/data/raw/all_equities_raw.parquet`
- **Processed features:** `overnight_drift_equities/data/processed/features_complete.parquet`
- **Datalake source:** `C:\Users\hobso\datalake`

### Notebooks
- **Phase 1:** Data acquisition and feature engineering
- **Phase 2-5:** Econometric models (VAR, GARCH, etc.)
- **Phase 6:** ML aggregation (LightGBM)
- **Phase 7:** Portfolio construction
- **Phase 8:** Walk-forward backtest

### Results
- **Performance metrics:** `overnight_drift_equities/results/backtest_summary.csv`
- **Equity curves:** `overnight_drift_equities/results/equity_curve.png`
- **Feature importance:** `overnight_drift_equities/results/feature_importance.csv`

## Next Steps

1. **Run Phase 1:** Data acquisition (00a, 00b, 00c notebooks)
2. **Verify data quality:** Check for missing data, outliers, biases
3. **Run Phase 2-5:** Econometric models
4. **Run Phase 6:** LightGBM aggregation
5. **Run Phase 7:** Portfolio construction
6. **Run Phase 8:** Walk-forward backtest
7. **Analyze results:** Compare to benchmarks, identify weaknesses
8. **Iterate:** Improve features, constraints, or models as needed

## Questions to Answer During Analysis

1. Does the overnight drift signal persist in individual equities?
2. Do market-relative features improve predictive power?
3. What is the optimal universe size (50 vs 100 vs 200 stocks)?
4. How sensitive is performance to transaction cost assumptions?
5. Which features contribute most to out-of-sample performance?
6. Does the signal degrade over time (2007 vs 2024)?
7. Are there sector-specific overnight drift effects?
8. How does performance compare to simple equal-weight overnight?
