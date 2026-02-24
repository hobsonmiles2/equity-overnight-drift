"""
Fetch GICS Sector Classifications for S&P 500 Stocks
===================================================

This script fetches sector data for all 596 stocks in our dataset
using yfinance library.

Output: gics_sector_mapping.json
"""

import json
import yfinance as yf
from pathlib import Path

# Load ticker list
metadata_path = Path('data/raw/download_metadata.json')
with open(metadata_path) as f:
    metadata = json.load(f)

tickers = metadata['universe']['ticker_list']

print(f"Fetching GICS sectors for {len(tickers)} tickers...")
print("="*80)

sector_mapping = {}
failed_tickers = []

for i, ticker in enumerate(tickers, 1):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        sector = info.get('sector', None)

        if sector:
            sector_mapping[ticker] = sector
            if i % 50 == 0:
                print(f"  Processed {i}/{len(tickers)} tickers...")
        else:
            failed_tickers.append(ticker)
            print(f"  ⚠ No sector found for {ticker}")

    except Exception as e:
        failed_tickers.append(ticker)
        print(f"  ✗ Failed to fetch {ticker}: {str(e)[:50]}")

print()
print("="*80)
print(f"✓ Successfully fetched sectors for {len(sector_mapping)} tickers")
print(f"✗ Failed: {len(failed_tickers)} tickers")

if failed_tickers:
    print(f"\nFailed tickers: {failed_tickers[:20]}")
    if len(failed_tickers) > 20:
        print(f"... and {len(failed_tickers) - 20} more")

# Show sector distribution
from collections import Counter
sector_counts = Counter(sector_mapping.values())

print("\nSector Distribution:")
print("-"*80)
for sector, count in sorted(sector_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {sector:35} {count:3} stocks")

# Save to JSON
output_path = Path('data/raw/gics_sector_mapping.json')
output_data = {
    'creation_date': str(Path(__file__).stat().st_mtime),
    'source': 'yfinance',
    'total_tickers': len(tickers),
    'successful': len(sector_mapping),
    'failed': len(failed_tickers),
    'failed_tickers': failed_tickers,
    'sector_mapping': sector_mapping
}

with open(output_path, 'w') as f:
    json.dump(output_data, f, indent=2)

print(f"\n✓ Saved sector mapping to: {output_path}")
print("="*80)
