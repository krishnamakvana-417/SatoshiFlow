"""
metrics.py
Sharpe ratio, max drawdown, win rate.
"""

import numpy as np
import pandas as pd


def sharpe_ratio(equity_curve: pd.Series, periods_per_year: int = 365, risk_free_rate: float = 0.0) -> float:
    """
    Annualized Sharpe ratio computed from daily-bar equity curve returns.
    periods_per_year = 365 for daily crypto data (trades 24/7).
    Use 252 if working with traditional market trading-day data,
    or scale accordingly for intraday bars (e.g. 365*24 for hourly).
    """
    returns = equity_curve.pct_change().dropna()
    if returns.std() == 0 or len(returns) == 0:
        return 0.0
    excess_returns = returns - (risk_free_rate / periods_per_year)
    return (excess_returns.mean() / returns.std()) * np.sqrt(periods_per_year)


def max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum peak-to-trough decline, as a negative percentage."""
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min() * 100  # negative %


def win_rate(trade_log: pd.DataFrame) -> float:
    """Percentage of closed trades with positive P&L."""
    if trade_log.empty:
        return 0.0
    wins = (trade_log["pnl_pct"] > 0).sum()
    return wins / len(trade_log) * 100


def summarize(equity_curve: pd.Series, trade_log: pd.DataFrame, initial_capital: float, periods_per_year: int = 365) -> dict:
    final_equity = equity_curve.iloc[-1] if len(equity_curve) else initial_capital
    total_return_pct = (final_equity - initial_capital) / initial_capital * 100

    return {
        "Initial Capital": round(initial_capital, 2),
        "Final Equity": round(final_equity, 2),
        "Total Return (%)": round(total_return_pct, 2),
        "Sharpe Ratio": round(sharpe_ratio(equity_curve, periods_per_year), 3),
        "Max Drawdown (%)": round(max_drawdown(equity_curve), 2),
        "Win Rate (%)": round(win_rate(trade_log), 2),
        "Total Trades": len(trade_log),
    }
