"""
main.py
SatoshiFlow - BTC/USD Strategy Backtest
Entry point: load data -> generate signals -> run backtest -> report metrics.

Usage:
    python main.py --data data/btc_usd_daily.csv

Expected CSV columns (case-insensitive): date/timestamp, open, high, low, close, volume
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt

from strategy import generate_signals
from backtest import Backtester
from metrics import summarize


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    date_col = "date" if "date" in df.columns else "timestamp"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df[required]


def main():
    parser = argparse.ArgumentParser(description="SatoshiFlow BTC/USD Backtester")
    parser.add_argument("--data", type=str, default="data/btc_usd_daily.csv", help="Path to OHLCV CSV")
    parser.add_argument("--initial_capital", type=float, default=1000.0)
    parser.add_argument("--brokerage_pct", type=float, default=0.0015)  # 0.15%
    parser.add_argument("--fast_span", type=int, default=12)
    parser.add_argument("--slow_span", type=int, default=26)
    parser.add_argument("--adx_period", type=int, default=14)
    parser.add_argument("--adx_threshold", type=float, default=20.0)
    parser.add_argument("--atr_period", type=int, default=14)
    parser.add_argument("--periods_per_year", type=int, default=365)  # daily crypto
    parser.add_argument("--plot", action="store_true", help="Show equity curve plot")
    parser.add_argument("--out", type=str, default="results", help="Output directory")
    args = parser.parse_args()

    print(f"Loading data from {args.data} ...")
    df = load_data(args.data)
    print(f"Loaded {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

    print("Generating signals ...")
    signal_df = generate_signals(
        df,
        fast_span=args.fast_span,
        slow_span=args.slow_span,
        adx_period=args.adx_period,
        adx_threshold=args.adx_threshold,
        atr_period=args.atr_period,
    )

    print("Running backtest ...")
    bt = Backtester(initial_capital=args.initial_capital, brokerage_pct=args.brokerage_pct)
    result = bt.run(signal_df)

    stats = summarize(
        result["equity_curve"],
        result["trade_log"],
        args.initial_capital,
        periods_per_year=args.periods_per_year,
    )

    print("\n=== PERFORMANCE SUMMARY ===")
    for k, v in stats.items():
        print(f"{k:20s}: {v}")

    import os
    os.makedirs(args.out, exist_ok=True)
    result["equity_curve"].to_csv(f"{args.out}/equity_curve.csv")
    result["trade_log"].to_csv(f"{args.out}/trade_log.csv", index=False)
    pd.Series(stats).to_csv(f"{args.out}/summary.csv")
    print(f"\nSaved equity_curve.csv, trade_log.csv, summary.csv to {args.out}/")

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(df.index, df["close"], label="BTC/USD Close", color="gray", alpha=0.6)
    axes[0].set_ylabel("Price (USD)")
    axes[0].set_title("BTC/USD Price")
    axes[0].legend()

    axes[1].plot(result["equity_curve"].index, result["equity_curve"], label="Strategy Equity", color="green")
    axes[1].axhline(args.initial_capital, color="black", linestyle="--", alpha=0.4, label="Initial Capital")
    axes[1].set_ylabel("Equity (USD)")
    axes[1].set_title("Strategy Equity Curve")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{args.out}/equity_curve.png", dpi=150)
    print(f"Saved equity_curve.png to {args.out}/")

    if args.plot:
        plt.show()


if __name__ == "__main__":
    main()
