"""
strategy.py
Signal logic: EMA fast/slow crossover, gated by ADX trend strength.
ATR is used downstream for stop-loss sizing in backtest.py.

Signal convention:
    1  -> go long / stay long
    0  -> flat / exit
   -1  -> not used in this long-only baseline (extend for shorting)
"""

import pandas as pd
from indicators import ema, adx, atr


def generate_signals(
    df: pd.DataFrame,
    fast_span: int = 12,
    slow_span: int = 26,
    adx_period: int = 14,
    adx_threshold: float = 20.0,
    atr_period: int = 14,
) -> pd.DataFrame:
    """
    df must have columns: open, high, low, close, volume (datetime index).
    Returns df with added indicator + signal columns.

    IMPORTANT: signal at row t is computed from data available AT close of t.
    The backtester acts on this signal at the OPEN of t+1 to avoid look-ahead bias.
    """
    out = df.copy()

    out["ema_fast"] = ema(out["close"], fast_span)
    out["ema_slow"] = ema(out["close"], slow_span)

    adx_df = adx(out["high"], out["low"], out["close"], adx_period)
    out["adx"] = adx_df["ADX"]
    out["plus_di"] = adx_df["+DI"]
    out["minus_di"] = adx_df["-DI"]

    out["atr"] = atr(out["high"], out["low"], out["close"], atr_period)

    # Trend direction from EMA crossover
    trend_up = out["ema_fast"] > out["ema_slow"]

    # Only trade when trend is strong enough (ADX filter)
    strong_trend = out["adx"] > adx_threshold

    out["signal"] = 0
    out.loc[trend_up & strong_trend, "signal"] = 1

    # Shift signal by 1 to simulate acting on next bar's open (no look-ahead)
    out["signal"] = out["signal"].shift(1).fillna(0)

    return out
