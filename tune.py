"""
tune.py
Grid search over strategy parameters to find the best Sharpe-optimized config.
Not part of the core deliverable, but used to justify parameter choices in the report.
"""

import itertools
import pandas as pd

from main import load_data
from strategy import generate_signals
from backtest import Backtester
from metrics import summarize

DATA_PATH = "data/btc_usd_daily_2019_2023.csv"
INITIAL_CAPITAL = 1000.0
BROKERAGE_PCT = 0.0015

fast_spans = [8, 12, 20]
slow_spans = [26, 40, 50]
adx_thresholds = [15, 20, 25]

results = []

df = load_data(DATA_PATH)

for fast, slow, adx_th in itertools.product(fast_spans, slow_spans, adx_thresholds):
    if fast >= slow:
        continue

    signal_df = generate_signals(
        df,
        fast_span=fast,
        slow_span=slow,
        adx_period=14,
        adx_threshold=adx_th,
        atr_period=14,
    )

    bt = Backtester(initial_capital=INITIAL_CAPITAL, brokerage_pct=BROKERAGE_PCT)
    result = bt.run(signal_df)
    stats = summarize(result["equity_curve"], result["trade_log"], INITIAL_CAPITAL)

    results.append({
        "fast_span": fast,
        "slow_span": slow,
        "adx_threshold": adx_th,
        **stats,
    })

results_df = pd.DataFrame(results).sort_values("Sharpe Ratio", ascending=False)
results_df.to_csv("results_tuning_grid.csv", index=False)

print(results_df.head(10).to_string(index=False))
print(f"\nSaved full grid ({len(results_df)} configs) to results_tuning_grid.csv")
