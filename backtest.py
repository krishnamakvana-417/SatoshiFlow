"""
backtest.py
Simple long-only position simulator with brokerage fees on entry and exit.
"""

import pandas as pd


class Backtester:
    def __init__(self, initial_capital: float = 1000.0, brokerage_pct: float = 0.0015):
        self.initial_capital = initial_capital
        self.brokerage_pct = brokerage_pct

    def run(self, df: pd.DataFrame) -> dict:
        """
        df must have columns: open, close, signal (0 or 1), and a datetime index.
        Executes at the OPEN price of each bar based on the previous bar's signal.
        Returns dict with equity_curve (pd.Series), trades (list of dicts), trade_log (DataFrame).
        """
        cash = self.initial_capital
        position_units = 0.0
        in_position = False
        entry_price = None

        equity_curve = []
        trades = []

        for i in range(len(df)):
            row = df.iloc[i]
            price_open = row["open"]
            signal = row["signal"]

            # Entry: signal flips to 1 and we're flat
            if signal == 1 and not in_position:
                fee = cash * self.brokerage_pct
                cash_after_fee = cash - fee
                position_units = cash_after_fee / price_open
                entry_price = price_open
                entry_date = df.index[i]
                cash = 0.0
                in_position = True

            # Exit: signal flips to 0 and we're in a position
            elif signal == 0 and in_position:
                gross_proceeds = position_units * price_open
                fee = gross_proceeds * self.brokerage_pct
                cash = gross_proceeds - fee

                pnl = cash - self.initial_capital if not trades else cash - trades[-1]["equity_after"]
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": df.index[i],
                    "entry_price": entry_price,
                    "exit_price": price_open,
                    "pnl_pct": (price_open - entry_price) / entry_price * 100,
                    "equity_after": cash,
                })

                position_units = 0.0
                in_position = False
                entry_price = None

            # Mark-to-market equity for this bar (use close price)
            if in_position:
                equity = position_units * row["close"]
            else:
                equity = cash

            equity_curve.append(equity)

        # If still in position at the end, close it out at last close for reporting
        if in_position:
            last_close = df["close"].iloc[-1]
            gross_proceeds = position_units * last_close
            fee = gross_proceeds * self.brokerage_pct
            cash = gross_proceeds - fee
            trades.append({
                "entry_date": entry_date,
                "exit_date": df.index[-1],
                "entry_price": entry_price,
                "exit_price": last_close,
                "pnl_pct": (last_close - entry_price) / entry_price * 100,
                "equity_after": cash,
            })
            equity_curve[-1] = cash

        equity_series = pd.Series(equity_curve, index=df.index, name="equity")
        trade_log = pd.DataFrame(trades)

        return {
            "equity_curve": equity_series,
            "trade_log": trade_log,
            "final_equity": equity_series.iloc[-1] if len(equity_series) else self.initial_capital,
        }
