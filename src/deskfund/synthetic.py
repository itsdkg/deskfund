"""Deterministic synthetic market data for tests, demos and offline runs.

Prices follow a seeded geometric random walk with a per-ticker drift and
volatility. Fundamentals are invented but internally consistent. None of it
describes a real company.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _seed(name: str) -> int:
    return zlib.crc32(name.encode())


def synthetic_prices(
    ticker: str,
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    drift: float | None = None,
    vol: float | None = None,
    market: np.ndarray | None = None,
    market_mix: float = 0.6,
) -> pd.DataFrame:
    rng = np.random.default_rng(_seed(ticker))
    idx = pd.bdate_range(start, end)
    n = len(idx)
    mu = drift if drift is not None else rng.uniform(-0.02, 0.18)
    sig = vol if vol is not None else rng.uniform(0.15, 0.40)
    eps = rng.standard_normal(n)
    if market is not None:
        eps = market_mix * market[:n] + np.sqrt(1 - market_mix**2) * eps
    r = (mu - 0.5 * sig**2) / 252 + sig / np.sqrt(252) * eps
    close = 100 * np.exp(np.cumsum(r))
    spread = np.abs(rng.standard_normal(n)) * sig / np.sqrt(252) * close
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


def synthetic_fundamentals(ticker: str, years: int = 4, end_year: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(_seed(ticker) + 1)
    g = rng.uniform(-0.03, 0.20)
    rev0 = rng.uniform(5e9, 80e9)
    gm, om = rng.uniform(0.25, 0.65), rng.uniform(0.05, 0.30)
    rows = []
    for i in range(years):
        rev = rev0 * (1 + g) ** i
        op = rev * (om + 0.005 * i)
        ni = op * 0.78
        ta = rev * rng.uniform(1.0, 1.4)
        eq = ta * 0.45
        shares = 1e9 * (1 - 0.01 * i)
        ocf = ni * rng.uniform(1.0, 1.3)
        capex = -rev * 0.05
        rows.append(
            {
                "revenue": rev,
                "gross_profit": rev * gm,
                "operating_income": op,
                "ebit": op,
                "ebitda": op + rev * 0.04,
                "net_income": ni,
                "eps": ni / shares,
                "interest_expense": rev * 0.005,
                "total_assets": ta,
                "total_liabilities": ta - eq,
                "current_assets": ta * 0.35,
                "current_liabilities": ta * 0.22,
                "equity": eq,
                "long_term_debt": ta * 0.18,
                "total_debt": ta * 0.22,
                "cash": ta * 0.10,
                "retained_earnings": eq * 0.6,
                "shares": shares,
                "operating_cash_flow": ocf,
                "capex": capex,
                "free_cash_flow": ocf + capex,
                "dividends_paid": -ni * 0.25,
            }
        )
    idx = pd.to_datetime([f"{end_year - years + 1 + i}-12-31" for i in range(years)])
    return pd.DataFrame(rows, index=idx)


def synthetic_macro(start: str = "2015-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    dgs10 = 2.5 + np.cumsum(rng.normal(0, 0.04, n))
    return pd.DataFrame(
        {
            "DGS10": dgs10,
            "T10Y2Y": 0.8 + np.cumsum(rng.normal(0, 0.02, n)),
            "BAA10Y": 2.0 + np.abs(np.cumsum(rng.normal(0, 0.01, n))),
            "DTB3": np.clip(1.5 + np.cumsum(rng.normal(0, 0.02, n)), 0, None),
            "VIXCLS": 15 + 8 * np.abs(np.sin(np.arange(n) / 120)) + rng.normal(0, 1, n),
        },
        index=idx,
    )


@dataclass
class SyntheticProvider:
    """Drop-in replacement for :class:`deskfund.data.YahooProvider` with no network."""

    start: str = "2015-01-01"
    end: str = "2024-12-31"

    def __post_init__(self) -> None:
        n = len(pd.bdate_range(self.start, self.end))
        self._market = np.random.default_rng(42).standard_normal(n)

    def prices(self, tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
        out = {}
        for t in tickers:
            if t == "SPY":
                df = synthetic_prices(
                    t, self.start, self.end, drift=0.09, vol=0.16, market=self._market, market_mix=0.95
                )
            else:
                df = synthetic_prices(t, self.start, self.end, market=self._market)
            out[t] = df.loc[start:end] if end else df.loc[start:]
        return out

    def fundamentals(self, ticker: str) -> pd.DataFrame:
        return synthetic_fundamentals(ticker, end_year=pd.Timestamp(self.end).year)

    def meta(self, ticker: str) -> dict[str, float]:
        f = self.fundamentals(ticker)
        px = float(self.prices([ticker], self.start)[ticker]["close"].iloc[-1])
        shares = float(f["shares"].iloc[-1])
        return {"shares": shares, "market_cap": shares * px}

    def macro(self, start: str, end: str | None = None) -> pd.DataFrame:
        m = synthetic_macro(self.start, self.end)
        return m.loc[start:end] if end else m.loc[start:]

    def news(self, ticker: str) -> list[str]:
        return [
            f"{ticker} beats estimates as profit rises",
            f"Analysts upgrade {ticker} after strong quarter",
            f"{ticker} faces antitrust probe in Europe",
        ]
