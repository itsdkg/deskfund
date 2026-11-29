"""Momentum and technical skills computed from daily prices only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import MarketData, SkillResult, clip, missing, ramp, require_history, skill


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


@skill("momentum")
def sma_cross(data: MarketData, fast: int = 50, slow: int = 200) -> SkillResult:
    """Fast vs slow simple moving average ("golden cross" when fast is above slow).

    Value is fast/slow - 1. Score saturates at a 10% gap.
    """
    n = "sma_cross"
    c = require_history(data, slow)
    f, s = c.iloc[-fast:].mean(), c.iloc[-slow:].mean()
    gap = f / s - 1
    state = "above" if gap > 0 else "below"
    return SkillResult(n, gap, f"SMA{fast} {state} SMA{slow} by {gap:+.1%}", score=clip(gap / 0.10))


@skill("momentum")
def ema_cross(data: MarketData, fast: int = 12, slow: int = 26) -> SkillResult:
    """Fast vs slow exponential moving average; value is fast/slow - 1."""
    n = "ema_cross"
    c = require_history(data, slow * 3).iloc[-slow * 10 :]
    gap = _ema(c, fast).iloc[-1] / _ema(c, slow).iloc[-1] - 1
    return SkillResult(n, gap, f"EMA{fast}/EMA{slow} gap {gap:+.2%}", score=clip(gap / 0.05))


@skill("momentum")
def rsi(data: MarketData, period: int = 14) -> SkillResult:
    """Wilder's Relative Strength Index (0-100).

    Read as trend confirmation: 50-70 is healthy strength, above 80 overbought,
    below 30 weak.
    """
    n = "rsi"
    c = require_history(data, period + 1).iloc[-period * 15 :]
    d = c.diff().dropna()
    up = d.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    v = 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)
    if v > 80:
        score, label = -0.3, "overbought"
    elif v < 30:
        score, label = -0.5, "weak"
    else:
        score, label = ramp(v, 35, 65), "neutral"
    return SkillResult(n, float(v), f"RSI({period}) {v:.0f} ({label})", score=score)


@skill("momentum")
def macd(data: MarketData, fast: int = 12, slow: int = 26, signal: int = 9) -> SkillResult:
    """MACD histogram (MACD line minus signal line) normalised by price."""
    n = "macd"
    c = require_history(data, slow + signal).iloc[-slow * 10 :]
    line = _ema(c, fast) - _ema(c, slow)
    hist = line - _ema(line, signal)
    v = float(hist.iloc[-1] / c.iloc[-1])
    side = "above" if v > 0 else "below"
    return SkillResult(n, v, f"MACD {side} signal ({v:+.3%} of price)", score=clip(v / 0.005))


@skill("momentum")
def breakout_52w(data: MarketData, window: int = 252) -> SkillResult:
    """Position of the close inside its 52-week range (0 = low, 1 = high).

    A close at a new 52-week high is a Donchian-style breakout.
    """
    n = "breakout_52w"
    c = require_history(data, 60).iloc[-window:]
    lo, hi = c.min(), c.max()
    pos = 0.5 if hi == lo else float((c.iloc[-1] - lo) / (hi - lo))
    tag = " - breakout" if c.iloc[-1] >= hi else ""
    return SkillResult(n, pos, f"at {pos:.0%} of 52w range{tag}", score=ramp(pos, 0.2, 0.9))


@skill("momentum", needs=("prices", "benchmark"))
def relative_strength(data: MarketData, lookback: int = 126) -> SkillResult:
    """Excess return over the benchmark across ``lookback`` days (default ~6 months)."""
    n = "relative_strength"
    if data.benchmark is None or data.benchmark.empty:
        return missing(n, "benchmark")
    c = require_history(data, lookback + 1)
    b = data.benchmark.dropna()
    if len(b) < lookback + 1:
        return missing(n, "benchmark history")
    r = c.iloc[-1] / c.iloc[-lookback - 1] - 1
    rb = b.iloc[-1] / b.iloc[-lookback - 1] - 1
    ex = float(r - rb)
    return SkillResult(n, ex, f"{r:+.1%} vs benchmark {rb:+.1%} over {lookback}d", score=clip(ex / 0.15))


@skill("momentum")
def momentum_12_1(data: MarketData) -> SkillResult:
    """Classic cross-sectional momentum: return from 12 months ago to 1 month ago."""
    n = "momentum_12_1"
    c = require_history(data, 253)
    v = float(c.iloc[-22] / c.iloc[-253] - 1)
    return SkillResult(n, v, f"12-1 month return {v:+.1%}", score=clip(v / 0.30))


@skill("momentum")
def bollinger_position(data: MarketData, window: int = 20, k: float = 2.0) -> SkillResult:
    """Close expressed in standard deviations from its 20-day mean (%b style z-score)."""
    n = "bollinger_position"
    c = require_history(data, window).iloc[-window:]
    sd = c.std()
    z = 0.0 if sd == 0 else float((c.iloc[-1] - c.mean()) / sd)
    if z > k:
        label = "above upper band"
    elif z < -k:
        label = "below lower band"
    else:
        label = "inside bands"
    return SkillResult(n, z, f"{z:+.2f} sd from 20d mean ({label})", score=clip(z / k) * 0.5)


@skill("momentum")
def stochastic(data: MarketData, period: int = 14, smooth: int = 3) -> SkillResult:
    """Stochastic oscillator %D: smoothed position of the close in the high-low range (0-100)."""
    n = "stochastic"
    p = data.prices.iloc[-(period + smooth + 5) :]
    if len(p) < period + smooth:
        raise ValueError("not enough history")
    hi = p["high"].rolling(period).max()
    lo = p["low"].rolling(period).min()
    k = 100 * (p["close"] - lo) / (hi - lo).replace(0, np.nan)
    d = float(k.rolling(smooth).mean().iloc[-1])
    if np.isnan(d):
        d = 50.0
    return SkillResult(n, d, f"stochastic %D {d:.0f}", score=ramp(d, 20, 80) * 0.5)


@skill("momentum")
def obv_trend(data: MarketData, window: int = 60) -> SkillResult:
    """Slope of on-balance volume over ``window`` days, scaled by average volume.

    Rising OBV means volume flows in on up days, which tends to confirm a trend.
    """
    n = "obv_trend"
    p = data.prices.iloc[-(window + 1) :]
    if len(p) < window + 1 or p["volume"].sum() == 0:
        return missing(n, "volume history")
    direction = np.sign(p["close"].diff().fillna(0))
    obv = (direction * p["volume"]).cumsum().to_numpy()[1:]
    slope = np.polyfit(np.arange(len(obv)), obv, 1)[0]
    v = float(slope / p["volume"].mean())
    return SkillResult(n, v, f"OBV slope {v:+.2f} avg-volumes/day", score=clip(v / 0.3))


@skill("momentum")
def price_vs_200dma(data: MarketData, window: int = 200) -> SkillResult:
    """Distance of the close from its 200-day moving average (trend filter)."""
    n = "price_vs_200dma"
    c = require_history(data, window)
    v = float(c.iloc[-1] / c.iloc[-window:].mean() - 1)
    return SkillResult(n, v, f"{v:+.1%} vs 200-day average", score=clip(v / 0.10))


@skill("momentum")
def rate_of_change(data: MarketData, period: int = 63) -> SkillResult:
    """Percent change over ``period`` days (default one quarter)."""
    n = "rate_of_change"
    c = require_history(data, period + 1)
    v = float(c.iloc[-1] / c.iloc[-period - 1] - 1)
    return SkillResult(n, v, f"{period}d change {v:+.1%}", score=clip(v / 0.15))


@skill("momentum")
def distance_from_high(data: MarketData, window: int = 252) -> SkillResult:
    """Percent below the trailing 52-week closing high (0 means at the high)."""
    n = "distance_from_high"
    c = require_history(data, 20).iloc[-window:]
    v = float(c.iloc[-1] / c.max() - 1)
    return SkillResult(n, v, f"{v:.1%} from 52w high", score=ramp(v, -0.30, 0.0))
