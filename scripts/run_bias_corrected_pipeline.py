"""
BIAS-CORRECTED PIPELINE RUNNER
==============================

This script runs the corrected pipeline with all bias fixes applied.
Run this instead of manually executing notebooks.

Order:
1. Phase 3B: Rolling spillover (with lagged dates)
2. Phase 2: Regime detection (with lagged assignment)
3. Phase 4: Walk-forward GARCH
4. Phase 5: Quantile regression (no same-day features)

Usage:
    python scripts/run_bias_corrected_pipeline.py
"""

import pandas as pd
import numpy as np
import warnings
import time
import json
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data' / 'processed'
RESULTS_DIR = PROJECT_ROOT / 'results'

print("=" * 80)
print("BIAS-CORRECTED PIPELINE RUNNER")
print("=" * 80)
print(f"Started: {datetime.now()}")
print()

# =============================================================================
# PHASE 2: REGIME DETECTION WITH LAGGED ASSIGNMENT
# =============================================================================

def run_phase2_regimes():
    """Apply lagged regime assignment to existing HMM results."""

    print("=" * 80)
    print("PHASE 2: REGIME DETECTION (BIAS-CORRECTED)")
    print("=" * 80)
    print()

    # Load existing regime file
    regime_file = RESULTS_DIR / 'regime_detection' / 'hmm_regimes_CORRECTED.parquet'

    if not regime_file.exists():
        print("ERROR: Regime file not found. Run Phase 2 notebook first.")
        return None

    regimes = pd.read_parquet(regime_file)
    regimes = regimes.reset_index()

    print(f"Loaded regimes: {regimes.shape}")
    print(f"Date range: {regimes['date'].min()} to {regimes['date'].max()}")
    print()

    # Apply lag to regime assignment
    REGIME_LAG = 5  # Match spillover STEP_SIZE

    print(f"Applying {REGIME_LAG}-day lag to regime assignment...")

    # Shift regime labels forward (so regime[t] only uses info from t-LAG)
    regimes_lagged = regimes.copy()
    regimes_lagged['regime_label'] = regimes_lagged['regime_label'].shift(REGIME_LAG)

    # Fill initial NaN with first known regime
    first_regime = regimes['regime_label'].iloc[REGIME_LAG]
    regimes_lagged['regime_label'] = regimes_lagged['regime_label'].fillna(first_regime)

    # Also lag spillover if present
    if 'spillover' in regimes_lagged.columns:
        regimes_lagged['spillover'] = regimes_lagged['spillover'].shift(REGIME_LAG)
        regimes_lagged['spillover'] = regimes_lagged['spillover'].bfill()

    print("Regime distribution (lagged):")
    for label, count in regimes_lagged['regime_label'].value_counts().items():
        print(f"  {label}: {count} ({count/len(regimes_lagged)*100:.1f}%)")
    print()

    # Save lagged version
    output_file = RESULTS_DIR / 'regime_detection' / 'hmm_regimes_LAGGED.parquet'
    regimes_lagged.set_index('date').to_parquet(output_file)
    print(f"Saved: {output_file}")

    return regimes_lagged


# =============================================================================
# PHASE 4: WALK-FORWARD GARCH (Simplified version)
# =============================================================================

def run_phase4_garch_walkforward():
    """
    Run walk-forward GARCH with periodic refitting.

    This is a simplified version that:
    1. Refits every 60 days
    2. Only uses data up to forecast date
    3. Stores time-varying parameters
    """

    print("=" * 80)
    print("PHASE 4: WALK-FORWARD GARCH (BIAS-CORRECTED)")
    print("=" * 80)
    print()

    try:
        from arch import arch_model
    except ImportError:
        print("ERROR: arch package not installed. Run: pip install arch")
        return None

    # Load data
    features = pd.read_parquet(DATA_DIR / 'features_complete.parquet')
    regimes = pd.read_parquet(RESULTS_DIR / 'regime_detection' / 'hmm_regimes_LAGGED.parquet')
    regimes = regimes.reset_index()

    print(f"Features: {features.shape}")
    print(f"Regimes: {regimes.shape}")
    print()

    # Merge
    df = features.merge(regimes[['date', 'regime_label', 'spillover']], on='date', how='left')
    df['regime_label'] = df.groupby('symbol')['regime_label'].ffill()

    # Parameters
    REFIT_FREQUENCY = 60
    MIN_HISTORY = 252

    print(f"Walk-forward parameters:")
    print(f"  Refit frequency: {REFIT_FREQUENCY} days")
    print(f"  Minimum history: {MIN_HISTORY} days")
    print()

    # Get symbols with enough data
    symbol_counts = df.groupby('symbol').size()
    valid_symbols = symbol_counts[symbol_counts >= MIN_HISTORY + 100].index.tolist()

    print(f"Symbols with sufficient data: {len(valid_symbols)}")
    print()

    # Storage
    all_forecasts = []

    # Process each symbol
    start_time = time.time()

    for idx, symbol in enumerate(valid_symbols):
        if idx % 50 == 0:
            elapsed = time.time() - start_time
            print(f"Processing {symbol} ({idx+1}/{len(valid_symbols)}) - {elapsed:.0f}s elapsed")

        symbol_data = df[df['symbol'] == symbol].sort_values('date').reset_index(drop=True)
        returns_pct = symbol_data['overnight_return'].values * 100
        dates = symbol_data['date'].values
        regimes_arr = symbol_data['regime_label'].values

        # Walk-forward
        current_model = None
        last_refit = -REFIT_FREQUENCY
        current_params = {}

        for i in range(len(returns_pct)):
            # Skip until enough history
            if i < MIN_HISTORY:
                all_forecasts.append({
                    'date': dates[i],
                    'symbol': symbol,
                    'regime': regimes_arr[i] if i < len(regimes_arr) else None,
                    'vol_forecast_oos': np.nan,
                    'realized_vol': np.abs(returns_pct[i]) / 100 if i > 0 else np.nan,
                    'garch_omega': np.nan,
                    'garch_alpha': np.nan,
                    'garch_beta': np.nan,
                })
                continue

            # Refit if needed
            if i - last_refit >= REFIT_FREQUENCY or current_model is None:
                train_returns = returns_pct[:i]

                try:
                    model = arch_model(
                        train_returns,
                        vol='Garch', p=1, q=1,
                        mean='Constant', rescale=True
                    )
                    current_model = model.fit(disp='off', show_warning=False)
                    last_refit = i

                    # Extract parameters
                    current_params = {
                        'omega': current_model.params.get('omega', np.nan),
                        'alpha': current_model.params.get('alpha[1]', np.nan),
                        'beta': current_model.params.get('beta[1]', np.nan),
                    }
                except Exception:
                    pass

            # Forecast
            if current_model is not None:
                try:
                    forecast = current_model.forecast(horizon=1, reindex=False)
                    forecast_var = forecast.variance.values[-1, 0]
                    forecast_vol = np.sqrt(forecast_var) / 100
                except Exception:
                    forecast_vol = np.nan
            else:
                forecast_vol = np.nan

            all_forecasts.append({
                'date': dates[i],
                'symbol': symbol,
                'regime': regimes_arr[i] if i < len(regimes_arr) else None,
                'vol_forecast_oos': forecast_vol,
                'realized_vol': np.abs(returns_pct[i]) / 100,
                'garch_omega': current_params.get('omega', np.nan),
                'garch_alpha': current_params.get('alpha', np.nan),
                'garch_beta': current_params.get('beta', np.nan),
            })

    print()
    print(f"Total time: {time.time() - start_time:.0f}s")
    print()

    # Convert to DataFrame
    vol_df = pd.DataFrame(all_forecasts)

    print(f"Forecasts generated: {len(vol_df):,}")
    print(f"Non-null forecasts: {vol_df['vol_forecast_oos'].notna().sum():,}")
    print()

    # Validate - parameters should vary over time
    param_variation = vol_df.groupby('symbol')['garch_omega'].nunique().mean()
    print(f"Average unique GARCH params per symbol: {param_variation:.1f}")
    if param_variation > 1:
        print("  -> Walk-forward confirmed (params vary over time)")
    else:
        print("  -> WARNING: Params not varying as expected")
    print()

    # Correlation check
    clean = vol_df[['vol_forecast_oos', 'realized_vol']].dropna()
    if len(clean) > 100:
        corr = clean['vol_forecast_oos'].corr(clean['realized_vol'])
        print(f"Forecast vs Realized correlation: {corr:.4f}")

    # Save
    output_file = RESULTS_DIR / 'garch_volatility' / 'volatility_features_WALKFORWARD.parquet'
    vol_df.to_parquet(output_file, index=False)
    print(f"Saved: {output_file}")

    return vol_df


# =============================================================================
# PHASE 5: QUANTILE REGRESSION (NO SAME-DAY FEATURES)
# =============================================================================

def run_phase5_quantile():
    """
    Run quantile regression with bias-corrected features.

    Removed same-day features:
    - spy_overnight_return
    - sector_overnight_mean
    - overnight_rank
    - overnight_zscore
    """

    print("=" * 80)
    print("PHASE 5: QUANTILE REGRESSION (BIAS-CORRECTED)")
    print("=" * 80)
    print()

    from statsmodels.regression.quantile_regression import QuantReg
    import statsmodels.api as sm

    # Load data
    features = pd.read_parquet(DATA_DIR / 'features_complete.parquet')
    regimes = pd.read_parquet(RESULTS_DIR / 'regime_detection' / 'hmm_regimes_LAGGED.parquet')
    regimes = regimes.reset_index()

    # Try walk-forward GARCH first, fall back to original
    vol_file = RESULTS_DIR / 'garch_volatility' / 'volatility_features_WALKFORWARD.parquet'
    if not vol_file.exists():
        vol_file = RESULTS_DIR / 'garch_volatility' / 'volatility_features_FINAL.parquet'

    vol_features = pd.read_parquet(vol_file)

    print(f"Features: {features.shape}")
    print(f"Regimes: {regimes.shape}")
    print(f"Vol features: {vol_features.shape}")
    print()

    # Merge
    df = features.merge(regimes[['date', 'regime_label', 'spillover']], on='date', how='left')
    df = df.merge(vol_features[['date', 'symbol', 'vol_forecast_oos']], on=['date', 'symbol'], how='left')

    # Forward-fill
    df = df.sort_values(['symbol', 'date'])
    df['regime_label'] = df.groupby('symbol')['regime_label'].ffill()
    df['spillover'] = df.groupby('symbol')['spillover'].ffill()
    df['vol_forecast_oos'] = df.groupby('symbol')['vol_forecast_oos'].ffill(limit=7)

    # Drop missing regime/target
    df = df.dropna(subset=['regime_label', 'overnight_return'])

    print(f"After merge and clean: {df.shape}")
    print()

    # Create regime_numeric
    regime_map = {
        'Low Spillover': 0,
        'Medium Spillover': 1,
        'High Spillover': 2,
        'Extreme Spillover': 3
    }
    df['regime_numeric'] = df['regime_label'].map(regime_map)

    # BIAS-CORRECTED FEATURES (no same-day leakage)
    quantile_features = [
        'regime_numeric',
        'vol_forecast_oos',
        'VIXCLS',
        'overnight_return_lag1',
        'overnight_return_lag2',
        'overnight_return_lag5',
        'overnight_return_ma5',
        'overnight_return_ma20',
        'overnight_volatility_5d',
        'overnight_volatility_20d',
        'sector_overnight_lag1',
        'day_of_week',
        'is_monday',
        'is_friday',
    ]

    # Filter to available features
    available = [f for f in quantile_features if f in df.columns]
    print(f"Features used: {len(available)}")
    for f in available:
        print(f"  - {f}")
    print()

    print("REMOVED (same-day leakage):")
    print("  - spy_overnight_return")
    print("  - sector_overnight_mean")
    print("  - overnight_rank")
    print("  - overnight_zscore")
    print()

    # Prepare data
    optional = ['vol_forecast_oos']
    core = [f for f in available if f not in optional]

    df_qr = df[core + ['overnight_return', 'symbol', 'date']].dropna()

    # Add optional features
    for feat in optional:
        if feat in df.columns:
            df_qr[feat] = df.loc[df_qr.index, feat]

    print(f"Observations for regression: {len(df_qr):,}")
    print()

    # Fit quantile regressions
    X = df_qr[available].copy()
    for col in optional:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].median())

    y = df_qr['overnight_return']
    X = sm.add_constant(X)

    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
    results = {}

    print("Fitting quantile regressions...")
    for q in quantiles:
        print(f"  q={q:.2f}...", end=" ")
        start = time.time()
        model = QuantReg(y, X)
        res = model.fit(q=q, max_iter=1000)
        results[q] = res
        print(f"done ({time.time()-start:.1f}s, R2={res.prsquared:.4f})")

    print()

    # Generate predictions
    for q in quantiles:
        col = f'predicted_q{int(q*100):02d}'
        df_qr[col] = results[q].predict(X)

    # VALIDATION - correlation should be LOW now
    corr = df_qr['predicted_q50'].corr(df_qr['overnight_return'])
    print("=" * 60)
    print("VALIDATION")
    print("=" * 60)
    print(f"Prediction vs Actual correlation: {corr:.4f}")
    print()

    if corr > 0.5:
        print("WARNING: Correlation still high! Check for remaining leakage.")
    elif corr > 0.15:
        print("OK: Moderate correlation - some predictive power retained.")
    else:
        print("EXPECTED: Low correlation is realistic for overnight returns.")
    print()

    # Top coefficients
    print("Top coefficients (Q50):")
    coefs = results[0.50].params.drop('const').abs().sort_values(ascending=False)
    for feat in coefs.head(8).index:
        val = results[0.50].params[feat]
        print(f"  {feat}: {val:.6f}")
    print()

    # Save
    output_file = RESULTS_DIR / 'quantile_regression' / 'quantile_features_BIAS_CORRECTED.parquet'
    df_qr.to_parquet(output_file, index=False)
    print(f"Saved: {output_file}")

    return df_qr, results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':

    print("\n" + "=" * 80)
    print("STEP 1: PHASE 2 - LAGGED REGIME ASSIGNMENT")
    print("=" * 80 + "\n")

    regimes = run_phase2_regimes()

    print("\n" + "=" * 80)
    print("STEP 2: PHASE 4 - WALK-FORWARD GARCH")
    print("=" * 80 + "\n")

    # This takes a while, ask user
    print("Walk-forward GARCH takes 30-60 minutes.")
    print("Checking for existing walk-forward output...")

    walkforward_file = RESULTS_DIR / 'garch_volatility' / 'volatility_features_WALKFORWARD.parquet'
    if walkforward_file.exists():
        print(f"Found existing: {walkforward_file}")
        vol_df = pd.read_parquet(walkforward_file)
        param_variation = vol_df.groupby('symbol')['garch_omega'].nunique().mean()
        print(f"  Avg unique params: {param_variation:.1f}")

        if param_variation > 1:
            print("  Walk-forward already applied. Skipping re-run.")
            print("  (Delete the file to force re-run)")
        else:
            print("  File exists but params don't vary. Running walk-forward...")
            vol_df = run_phase4_garch_walkforward()
    else:
        print("No existing walk-forward file. Running...")
        vol_df = run_phase4_garch_walkforward()

    print("\n" + "=" * 80)
    print("STEP 3: PHASE 5 - BIAS-CORRECTED QUANTILE REGRESSION")
    print("=" * 80 + "\n")

    qr_df, qr_results = run_phase5_quantile()

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"Finished: {datetime.now()}")
    print()
    print("Output files:")
    print(f"  - {RESULTS_DIR / 'regime_detection' / 'hmm_regimes_LAGGED.parquet'}")
    print(f"  - {RESULTS_DIR / 'garch_volatility' / 'volatility_features_WALKFORWARD.parquet'}")
    print(f"  - {RESULTS_DIR / 'quantile_regression' / 'quantile_features_BIAS_CORRECTED.parquet'}")
