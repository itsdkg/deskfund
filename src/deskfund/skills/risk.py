"""Risk skills: how much a holding can hurt, and how much return per unit of pain."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .base import TRADING_DAYS, MarketData, SkillResult, missing, ramp, skill


def _rets(data: MarketData, window: int) -> pd.Series:
    r = data.returns.iloc[-window:]
    if len(r) < 40:
        raise ValueError(f"need 40 returns, have {len(r)}")
    return r


def drawdown_series(close: pd.Series) -> pd.Series:
    return close / close.cummax() - 1


@skill("risk")
def volatility(data: MarketData, window: int = 252) -> SkillResult:
    """Annualised standard deviation of daily returns. Under 20% is calm, over 45% wild."""
    n = "volatility"
    v = float(_rets(data, window).std() * math.sqrt(TRADING_DAYS))
    return SkillResult(n, v, f"annualised volatility {v:.1%}", score=ramp(v, 0.45, 0.20))


@skill("risk")
def downside_deviation(data: MarketData, window: int = 252) -> SkillResult:
    """Annualised deviation of negative daily returns only (the 'bad' volatility)."""
    n = "downside_deviation"
    r = _rets(data, window)
    v = float(np.sqrt((np.minimum(r, 0) ** 2).mean()) * math.sqrt(TRADING_DAYS))
    return SkillResult(n, v, f"downside deviation {v:.1%}", score=ramp(v, 0.30, 0.12))


@skill("risk", needs=("prices", "benchmark"))
def beta(data: MarketData, window: int = 252) -> SkillResult:
    """Sensitivity to the benchmark: cov(r, r_b) / var(r_b) over aligned daily returns."""
    n = "beta"
    if data.benchmark is None:
        return missing(n, "benchmark")
    rb = data.benchmark.pct_change()
    df = pd.concat([data.returns, rb], axis=1, join="inner").dropna().iloc[-window:]
    if len(df) < 40:
        return missing(n, "overlapping history")
    var = df.iloc[:, 1].var()
    b = float(df.iloc[:, 0].cov(df.iloc[:, 1]) / var) if var else 0.0
    return SkillResult(n, b, f"beta {b:.2f} vs benchmark", score=ramp(b, 1.6, 0.8))


@skill("risk")
def max_drawdown(data: MarketData, window: int = 756) -> SkillResult:
    """Largest peak-to-trough fall of the close over ``window`` days (default 3 years)."""
    n = "max_drawdown"
    c = data.close.iloc[-window:]
    if len(c) < 40:
        raise ValueError("not enough history")
    v = float(drawdown_series(c).min())
    return SkillResult(n, v, f"max drawdown {v:.1%}", score=ramp(v, -0.50, -0.15))


@skill("risk")
def var_historical(data: MarketData, level: float = 0.95, window: int = 504) -> SkillResult:
    """One-day historical Value at Risk: the loss exceeded on (1 - level) of days.

    Reported as a positive fraction of position value.
    """
    n = "var_historical"
    r = _rets(data, window)
    v = float(-np.quantile(r, 1 - level))
    return SkillResult(n, v, f"1-day {level:.0%} VaR {v:.2%}", score=ramp(v, 0.04, 0.015))


@skill("risk")
def cvar_historical(data: MarketData, level: float = 0.95, window: int = 504) -> SkillResult:
    """Conditional VaR (expected shortfall): average loss on the worst (1 - level) days."""
    n = "cvar_historical"
    r = _rets(data, window)
    cut = np.quantile(r, 1 - level)
    v = float(-r[r <= cut].mean())
    return SkillResult(n, v, f"1-day {level:.0%} CVaR {v:.2%}", score=ramp(v, 0.06, 0.02))


@skill("risk")
def sharpe(data: MarketData, window: int = 252, risk_free: float = 0.0) -> SkillResult:
    """Annualised Sharpe ratio of daily returns (excess over ``risk_free`` per year)."""
    n = "sharpe"
    r = _rets(data, window) - risk_free / TRADING_DAYS
    sd = r.std()
    v = float(r.mean() / sd * math.sqrt(TRADING_DAYS)) if sd else 0.0
    return SkillResult(n, v, f"Sharpe {v:.2f} over {len(r)}d", score=ramp(v, -0.5, 1.5))


@skill("risk")
def sortino(data: MarketData, window: int = 252) -> SkillResult:
    """Annualised Sortino ratio: mean return over downside deviation."""
    n = "sortino"
    r = _rets(data, window)
    dd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    v = float(r.mean() / dd * math.sqrt(TRADING_DAYS)) if dd else 0.0
    return SkillResult(n, v, f"Sortino {v:.2f}", score=ramp(v, -0.5, 2.0))


@skill("risk")
def calmar(data: MarketData, window: int = 756) -> SkillResult:
    """CAGR divided by the absolute max drawdown over ``window`` days."""
    n = "calmar"
    c = data.close.iloc[-window:]
    if len(c) < 120:
        raise ValueError("not enough history")
    years = (len(c) - 1) / TRADING_DAYS
    cagr = (c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1
    mdd = abs(drawdown_series(c).min())
    v = float(cagr / mdd) if mdd else 0.0
    return SkillResult(n, v, f"Calmar {v:.2f} (CAGR {cagr:.1%}, MDD {mdd:.1%})", score=ramp(v, 0.0, 1.0))


@skill("risk")
def ulcer_index(data: MarketData, window: int = 252) -> SkillResult:
    """Ulcer index: root-mean-square of percentage drawdowns (depth and duration of pain)."""
    n = "ulcer_index"
    c = data.close.iloc[-window:]
    if len(c) < 40:
        raise ValueError("not enough history")
    v = float(np.sqrt((drawdown_series(c) ** 2).mean()))
    return SkillResult(n, v, f"ulcer index {v:.1%}", score=ramp(v, 0.15, 0.03))
