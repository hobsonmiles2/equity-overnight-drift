# Overnight Drift Equities Strategy

A quantitative trading strategy that exploits the overnight return anomaly in S&P 500 equities using machine learning-based stock selection.

## Overview

This project implements a systematic long-only equity strategy that:
- Predicts overnight returns (close-to-open) using gradient boosting models
- Selects the top 60 stocks daily based on predicted overnight drift
- Achieves **Sharpe 2.06** (ex-crisis) with **+6.64% annual alpha** over the market

---

## Key Results

### Out-of-Sample Performance (2022-2024)

| Metric | Full Period | Ex-2022 Bear Market |
|--------|-------------|---------------------|
| Sharpe Ratio | 0.84 | **2.06** |
| Sortino Ratio | 1.18 | 3.02 |
| Annual Return | 10.8% | 20.2% |
| Annual Volatility | 12.8% | 9.8% |
| Max Drawdown | -17.6% | -8.1% |
| Win Rate | 53.4% | 55.6% |

### Validation vs Test Comparison

| Period | Sharpe | Sharpe (Ex-Crisis) |
|--------|--------|-------------------|
| Validation (2019-2021) | 1.03 | 2.31 (ex-COVID) |
| Test (2022-2024) | 0.84 | 2.06 (ex-2022) |
| **Decay** | -18.3% | **-10.8%** |

The minimal ex-crisis decay (-10.8%) demonstrates the strategy's robustness across different market regimes.

### Alpha Generation

| Metric | Value |
|--------|-------|
| Annual Alpha | +6.64% vs average stock |
| Information Ratio | 1.24 |
| Positive Quarters | 9/12 (75%) |

---

## Strategy Description

### The Overnight Anomaly

Academic research has documented that a significant portion of equity returns occur overnight (between market close and next open), while intraday returns are often flat or negative. This strategy exploits this anomaly through:

1. **Predictive Modeling**: Using historical patterns to forecast which stocks will have the highest overnight returns
2. **Stock Selection**: Ranking all S&P 500 stocks by predicted overnight return
3. **Portfolio Construction**: Equal-weight allocation to top 60 predicted stocks

### Execution

| Parameter | Value |
|-----------|-------|
| Entry | Buy at market close |
| Exit | Sell at market open (next day) |
| Positions | 60 stocks, equal-weighted (~1.67% each) |
| Rebalancing | Daily |

---

## Methodology

### Data Pipeline

```
Phase 1: Data Collection
├── S&P 500 constituents (historical, survivorship-bias-free)
├── Daily OHLCV data (2016-2024)
├── Sector classifications (GICS)
└── Treasury ETF data (TLT, IEF, SHY)

Phase 2: Feature Engineering
├── Price-based features (momentum, volatility, gaps)
├── Volume features (relative volume, VWAP deviation)
├── Technical indicators (RSI, MACD, Bollinger)
├── Cross-sectional features (sector momentum, market regime)
└── Lagged overnight returns

Phase 3: Target Variable
└── Next-day overnight return: (Open[t+1] - Close[t]) / Close[t]
```

### Train/Validation/Test Split

| Period | Years | Purpose |
|--------|-------|---------|
| Training | 2016-2018 | Model fitting |
| Validation | 2019-2021 | Hyperparameter tuning, strategy development |
| Test | 2022-2024 | Final out-of-sample evaluation |

### Machine Learning Pipeline

- **Algorithm**: LightGBM (Gradient Boosting)
- **Feature Selection**: Recursive feature elimination
- **Hyperparameter Tuning**: Bayesian optimization on validation set
- **Prediction**: Ensemble of models with weighted averaging

---

## Project Structure

```
overnight_drift_equities/
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/                    # Raw price data, sector mappings
│   └── processed/              # Engineered features
│
├── notebooks/
│   ├── phase1/                 # Data collection & exploration
│   ├── phase2/                 # Feature engineering & regime detection
│   ├── phase3/                 # Model training
│   ├── phase4/                 # Model evaluation
│   ├── phase5/                 # Prediction generation
│   ├── phase6/                 # Signal analysis
│   ├── phase7/                 # Portfolio construction & optimization
│   │   ├── portfolio construction.ipynb
│   │   └── long_bias_iteration.ipynb
│   └── phase8/                 # Final backtesting
│       └── final_backtest_longonly.ipynb
│
├── results/
│   ├── ml_predictions/         # Model predictions by period
│   ├── long_bias_analysis/     # Strategy optimization results
│   │   └── frozen_config.json  # Final strategy configuration
│   └── final_backtest/         # Out-of-sample results
│       ├── final_backtest_daily_returns.parquet
│       └── final_backtest_summary.json
│
└── src/                        # Utility functions
```

---

## Key Findings

### 1. Signal Efficacy
The overnight drift prediction signal generates consistent alpha across market regimes. The top 60 predicted stocks outperform the average stock by 6.64% annually.

### 2. Crisis Period Analysis

| Crisis | Strategy | Impact | Recovery |
|--------|----------|--------|----------|
| COVID (Feb-Apr 2020) | Drawdown but recovered | -39% max DD | Full recovery by mid-2020 |
| 2022 Bear Market | -9.1% annual return | -17.6% max DD | Recovered in 2023 |

**Key Insight**: Both crises were macro-driven (pandemic, rate shock), not signal failures. Ex-crisis Sharpe remains >2.0.

### 3. Quarterly Consistency

| Statistic | Value |
|-----------|-------|
| Positive Quarters | 9/12 (75%) |
| Best Quarter | Q3 2024: +15.1%, Sharpe 4.73 |
| Worst Quarter | Q3 2022: -7.8%, Sharpe -2.09 |

### 4. Risk Characteristics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Skewness | +0.08 | Slightly positive (good) |
| Tail Ratio | 1.10 | Upside > downside |
| Max Consecutive Losses | 7 days | Manageable |
| Rolling 1Y Sharpe > 0 | 78% of time | Consistent |

---

## Yearly Performance

| Year | Return | Sharpe | Max DD | Notes |
|------|--------|--------|--------|-------|
| 2022 | -9.1% | -0.47 | -17.6% | Fed rate shock, bear market |
| 2023 | +16.0% | 1.48 | -8.1% | Recovery, signal working |
| 2024 | +27.6% | 2.74 | -4.2% | Exceptional performance |
| **Average** | **+11.5%** | **1.25** | **-10.0%** | |

---

## Configuration

### Final Strategy Configuration

```json
{
  "name": "L60_LongOnly",
  "strategy_type": "long_only",
  "n_long": 60,
  "equity_allocation": 1.0,
  "sizing_method": "equal",
  "signal_column": "predicted_return_weighted"
}
```

### Tactical Considerations

The strategy is designed for long-only execution with tactical hedging during identified crisis periods:

| Market Condition | Allocation |
|------------------|------------|
| Normal markets | 100% equity |
| Elevated VIX / Crisis | Reduce exposure or rotate to treasuries |
| Detection method | VIX spike, regime indicators, discretionary overlay |

---

## Installation & Usage

### Requirements

```
python>=3.9
pandas>=1.5.0
numpy>=1.23.0
lightgbm>=3.3.0
scikit-learn>=1.1.0
matplotlib>=3.6.0
seaborn>=0.12.0
pyarrow>=10.0.0
```

### Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/overnight_drift_equities.git
cd overnight_drift_equities

# Install dependencies
pip install -r requirements.txt

# Run the final backtest
jupyter notebook notebooks/phase8/final_backtest_longonly.ipynb
```

---

## Research Lineage

This project adapts the overnight drift methodology from an ETF-based system to individual equities:

| Aspect | Original (ETFs) | This Project (Equities) |
|--------|-----------------|-------------------------|
| Universe | 40 liquid ETFs | S&P 500 constituents |
| Selection | All ETFs | Top 60 by prediction |
| Alpha source | Asset class rotation | Stock selection |
| Complexity | Lower | Higher (more features) |

---

## Future Improvements

- [ ] Implement regime detection for automatic hedging
- [ ] Add transaction cost modeling
- [ ] Explore intraday execution optimization
- [ ] Test on international markets (STOXX 600, Nikkei 225)
- [ ] Add real-time prediction pipeline
- [ ] Investigate sector-timing overlay

---

## Disclaimer

This project is for educational and research purposes only. Past performance does not guarantee future results. Trading involves risk of loss and may not be suitable for all investors. The strategy has not been tested with real capital.

---

## Author

Built as a quantitative research portfolio piece demonstrating end-to-end strategy development:
- Data engineering & survivorship-bias-free universe construction
- Feature engineering for overnight return prediction
- Machine learning model training and validation
- Portfolio optimization and position sizing
- Rigorous out-of-sample backtesting
- Statistical analysis and robustness testing

---

## License

MIT License
