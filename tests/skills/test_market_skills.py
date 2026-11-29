"""Momentum, risk, portfolio, macro and sentiment skills on constructed series."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from deskfund.skills import run_skill
from deskfund.skills.base import MarketData
from deskfund.skills.sentiment import headline_score
from tests.conftest import from_returns, make_prices

approx = pytest.approx


# ------------------------------------------------------------------ momentum
def test_sma_cross(rising):
    r = run_skill("sma_cross", rising)
    assert r.value == approx(374.5 / 299.5 - 1)
    assert r.score > 0


def test_ema_cross(rising):
    assert run_skill("ema_cross", rising).value > 0
    falling = MarketData("DN", prices=make_prices(np.arange(400, 100, -1, dtype=float)))
    assert run_skill("ema_cross", falling).value < 0


def test_rsi(rising):
    r = run_skill("rsi", rising)
    assert r.value == approx(100.0)
    assert "overbought" in r.explanation
    zigzag = MarketData("ZZ", prices=make_prices(100 + np.tile([0.0, 1.0], 100)))
    assert run_skill("rsi", zigzag).value == approx(50.0, abs=3)


def test_macd(rising):
    expo = MarketData("EX", prices=make_prices(100 * 1.002 ** np.arange(300) * (1 + 0.0 * np.arange(300))))
    accel = MarketData("AC", prices=make_prices(100 + 0.01 * np.arange(300) ** 2))
    assert run_skill("macd", accel).value > 0
    assert run_skill("macd", expo).value >= 0


def test_breakout_52w(rising):
    r = run_skill("breakout_52w", rising)
    assert r.value == approx(1.0)
    assert "breakout" in r.explanation


def test_relative_strength(rising):
    rising.benchmark = pd.Series(100.0, index=rising.prices.index)
    r = run_skill("relative_strength", rising, lookback=100)
    assert r.value == approx(399 / 299 - 1)
    assert run_skill("relative_strength", MarketData("X", prices=rising.prices)).value is None


def test_momentum_12_1(rising):
    c = rising.close
    assert run_skill("momentum_12_1", rising).value == approx(c.iloc[-22] / c.iloc[-253] - 1)


def test_bollinger_position():
    c = np.r_[np.tile([100.0, 102.0], 10), 110.0]
    r = run_skill("bollinger_position", MarketData("B", prices=make_prices(c)))
    s = pd.Series(c[-20:])
    assert r.value == approx((110 - s.mean()) / s.std())
    assert "above upper band" in r.explanation


def test_stochastic(rising):
    r = run_skill("stochastic", rising)
    assert 80 < r.value <= 100


def test_obv_trend(rising):
    assert run_skill("obv_trend", rising).value == approx(1.0, rel=0.05)


def test_price_vs_200dma(rising):
    assert run_skill("price_vs_200dma", rising).value == approx(399 / 299.5 - 1)


def test_rate_of_change(rising):
    assert run_skill("rate_of_change", rising, period=63).value == approx(399 / 336 - 1)


def test_distance_from_high():
    c = np.r_[np.linspace(100, 200, 100), np.full(10, 160.0)]
    assert run_skill("distance_from_high", MarketData("D", prices=make_prices(c))).value == approx(-0.2)


# ----------------------------------------------------------------------- risk
def _md_from_returns(r: np.ndarray) -> MarketData:
    return MarketData("R", prices=make_prices(from_returns(r)))


ALT = np.tile([0.01, -0.01], 150)


def test_volatility():
    md = _md_from_returns(ALT)
    assert run_skill("volatility", md).value == approx(pd.Series(ALT[-252:]).std() * math.sqrt(252), rel=1e-6)


def test_downside_deviation():
    md = _md_from_returns(ALT)
    expected = math.sqrt((np.minimum(ALT[-252:], 0) ** 2).mean()) * math.sqrt(252)
    assert run_skill("downside_deviation", md).value == approx(expected, rel=1e-6)


def test_beta(noisy):
    b = noisy.close.copy()
    r = noisy.returns
    stock = from_returns(2 * r.to_numpy())
    md = MarketData("S", prices=make_prices(stock, start=str(b.index[0].date())), benchmark=b)
    assert run_skill("beta", md).value == approx(2.0, rel=1e-6)


def test_max_drawdown():
    c = np.r_[np.linspace(100, 120, 30), np.linspace(120, 60, 30), np.linspace(60, 90, 30)]
    assert run_skill("max_drawdown", MarketData("M", prices=make_prices(c))).value == approx(-0.5)


def test_var_historical(noisy):
    r = noisy.returns.iloc[-504:]
    assert run_skill("var_historical", noisy).value == approx(-np.quantile(r, 0.05))


def test_cvar_historical(noisy):
    r = noisy.returns.iloc[-504:]
    cut = np.quantile(r, 0.05)
    v = run_skill("cvar_historical", noisy).value
    assert v == approx(-r[r <= cut].mean())
    assert v >= run_skill("var_historical", noisy).value


def test_sharpe(noisy):
    r = noisy.returns.iloc[-252:]
    assert run_skill("sharpe", noisy).value == approx(r.mean() / r.std() * math.sqrt(252))


def test_sortino(noisy):
    r = noisy.returns.iloc[-252:]
    dd = math.sqrt((np.minimum(r, 0) ** 2).mean())
    assert run_skill("sortino", noisy).value == approx(r.mean() / dd * math.sqrt(252))


def test_calmar():
    c = np.r_[np.linspace(100, 150, 200), np.linspace(150, 120, 53), np.linspace(120, 200, 252)]
    md = MarketData("C", prices=make_prices(c))
    years = (len(c) - 1) / 252
    cagr = (200 / 100) ** (1 / years) - 1
    assert run_skill("calmar", md).value == approx(cagr / 0.2, rel=1e-6)


def test_ulcer_index():
    flat_up = MarketData("U", prices=make_prices(np.linspace(100, 200, 100)))
    assert run_skill("ulcer_index", flat_up).value == approx(0.0)
    c = np.r_[np.full(50, 100.0), np.full(50, 90.0)]
    assert run_skill("ulcer_index", MarketData("V", prices=make_prices(c))).value == approx(math.sqrt(0.5 * 0.01))


# ------------------------------------------------------------------ portfolio
def _panel(vols=(0.01, 0.02), n=500, corr=0.0, seed=1) -> MarketData:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, len(vols)))
    common = rng.standard_normal((n, 1))
    z = math.sqrt(1 - corr) * z + math.sqrt(corr) * common
    cols = {f"A{i}": from_returns(z[:, i] * v) for i, v in enumerate(vols)}
    idx = pd.bdate_range("2020-01-01", periods=n + 1)
    return MarketData("PANEL", panel=pd.DataFrame(cols, index=idx))


def test_equal_weight():
    r = run_skill("equal_weight", _panel())
    assert r.detail == approx({"A0": 0.5, "A1": 0.5})


def test_inverse_volatility():
    w = run_skill("inverse_volatility", _panel()).detail
    assert w["A0"] == approx(2 / 3, abs=0.05)
    assert sum(w.values()) == approx(1.0)


def test_risk_parity():
    md = _panel(vols=(0.01, 0.02, 0.03))
    w = run_skill("risk_parity", md).detail
    from deskfund.skills.portfolio import erc_weights, shrunk_cov

    r = md.panel.pct_change().dropna().iloc[-252:]
    cov = shrunk_cov(r)
    x = erc_weights(cov)
    rc = x * (cov @ x)
    assert rc / rc.sum() == approx(np.full(3, 1 / 3), abs=1e-4)
    assert w["A0"] > w["A1"] > w["A2"]


def test_min_variance():
    w = run_skill("min_variance", _panel()).detail
    assert w["A0"] == approx(0.8, abs=0.06)  # uncorrelated: w proportional to 1/var -> 4:1
    assert min(w.values()) >= 0


def test_kelly_capped(noisy):
    r = noisy.returns.iloc[-252:]
    raw = r.mean() * 252 / (r.var() * 252)
    res = run_skill("kelly_capped", noisy)
    assert res.detail["raw_kelly"] == approx(raw)
    assert res.value == approx(min(max(raw * 0.5, 0), 0.25))
    down = _md_from_returns(np.full(300, -0.001) + np.tile([0.002, -0.002], 150))
    assert run_skill("kelly_capped", down).value == 0.0


def test_correlation_clustering():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(400), rng.standard_normal(400)
    idx = pd.bdate_range("2020-01-01", periods=401)
    cols = {
        "X1": from_returns(0.01 * a),
        "X2": from_returns(0.01 * (a + 0.1 * rng.standard_normal(400))),
        "Y1": from_returns(0.01 * b),
        "Y2": from_returns(0.01 * (b + 0.1 * rng.standard_normal(400))),
    }
    r = run_skill("correlation_clustering", MarketData("P", panel=pd.DataFrame(cols, index=idx)))
    assert r.value == 2
    assert r.detail["X1"] == r.detail["X2"] != r.detail["Y1"] == r.detail["Y2"]


def test_diversification_ratio():
    same = _panel(vols=(0.01, 0.01), corr=1.0)
    assert run_skill("diversification_ratio", same).value == approx(1.0, abs=1e-6)
    indep = _panel(vols=(0.01, 0.01), corr=0.0)
    assert run_skill("diversification_ratio", indep).value == approx(math.sqrt(2), rel=0.1)


# ---------------------------------------------------------------------- macro
def _macro(**cols) -> MarketData:
    idx = pd.bdate_range("2020-01-01", periods=300)
    return MarketData("M", macro=pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=idx))


def test_yield_curve_slope():
    r = run_skill("yield_curve_slope", _macro(T10Y2Y=np.full(300, -0.4)))
    assert r.value == approx(-0.4)
    assert "inverted" in r.explanation and r.score < 0


def test_rate_trend():
    r = run_skill("rate_trend", _macro(DGS10=np.linspace(2, 5, 300)))
    assert r.value == approx(3 * 126 / 299)
    assert r.score < 0


def test_credit_spread():
    s = np.r_[np.full(299, 2.0), 3.0]
    r = run_skill("credit_spread", _macro(BAA10Y=s))
    assert r.value == 3.0 and r.score == approx(-1.0)


def test_volatility_regime():
    assert "stressed" in run_skill("volatility_regime", _macro(VIXCLS=np.full(300, 40.0))).explanation
    assert run_skill("volatility_regime", MarketData("X")).value is None


# ------------------------------------------------------------------ sentiment
def test_headline_sentiment():
    md = MarketData("S", news=["Shares surge after record profit", "Regulator opens probe", "Company holds meeting"])
    r = run_skill("headline_sentiment", md)
    assert r.value == approx((1 - 1 + 0) / 3)
    assert headline_score("Results not weak") == 1.0
    assert run_skill("headline_sentiment", MarketData("E")).value is None
