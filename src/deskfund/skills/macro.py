"""Macro regime skills built on free FRED series.

All of them read ``data.macro`` (daily frame indexed by date) and describe
the market-wide backdrop, so their score is the same for every ticker.
Positive scores mean a friendlier regime for equities.
"""

from __future__ import annotations

import pandas as pd

from .base import MarketData, SkillResult, clip, missing, ramp, skill

M = ("macro",)


def _series(data: MarketData, col: str, min_len: int = 2) -> pd.Series | None:
    if data.macro is None or col not in data.macro:
        return None
    s = data.macro[col].dropna()
    return s if len(s) >= min_len else None


@skill("macro", needs=M)
def yield_curve_slope(data: MarketData) -> SkillResult:
    """10-year minus 2-year Treasury yield (FRED T10Y2Y), in percentage points.

    An inverted curve (below 0) has preceded most US recessions, though with
    long and variable lags.
    """
    n = "yield_curve_slope"
    s = _series(data, "T10Y2Y")
    if s is None:
        return missing(n, "T10Y2Y")
    v = float(s.iloc[-1])
    state = "inverted" if v < 0 else "flat" if v < 0.5 else "normal"
    return SkillResult(n, v, f"10y-2y spread {v:+.2f} pp ({state})", score=ramp(v, -0.5, 1.0) * 0.5)


@skill("macro", needs=M)
def rate_trend(data: MarketData, lookback: int = 126) -> SkillResult:
    """Change in the 10-year Treasury yield (FRED DGS10) over ``lookback`` days.

    Sharply rising yields tighten financial conditions and pressure valuations.
    """
    n = "rate_trend"
    s = _series(data, "DGS10", lookback + 1)
    if s is None:
        return missing(n, "DGS10 history")
    d = float(s.iloc[-1] - s.iloc[-lookback - 1])
    return SkillResult(n, d, f"10y yield {s.iloc[-1]:.2f}% ({d:+.2f} pp over {lookback}d)", score=clip(-d / 1.0) * 0.5)


@skill("macro", needs=M)
def credit_spread(data: MarketData, lookback: int = 252) -> SkillResult:
    """Moody's Baa corporate yield minus 10-year Treasury (FRED BAA10Y) vs its 1-year median.

    Widening spreads signal credit stress and usually coincide with equity drawdowns.
    """
    n = "credit_spread"
    s = _series(data, "BAA10Y", 20)
    if s is None:
        return missing(n, "BAA10Y")
    v = float(s.iloc[-1])
    med = float(s.iloc[-lookback:].median())
    d = v - med
    return SkillResult(n, v, f"Baa spread {v:.2f} pp ({d:+.2f} vs 1y median)", score=clip(-d / 0.5))


@skill("macro", needs=M)
def volatility_regime(data: MarketData) -> SkillResult:
    """CBOE VIX level (FRED VIXCLS): calm under 15, stressed over 30."""
    n = "volatility_regime"
    s = _series(data, "VIXCLS", 1)
    if s is None:
        return missing(n, "VIXCLS")
    v = float(s.iloc[-1])
    state = "calm" if v < 15 else "normal" if v < 22 else "elevated" if v < 30 else "stressed"
    return SkillResult(n, v, f"VIX {v:.1f} ({state})", score=ramp(v, 35, 14))
