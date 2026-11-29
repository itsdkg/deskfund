"""Shared offline fixtures.

``fixtures/acme_fundamentals.csv`` describes a fictional company ("ACME") with
round numbers so every fundamental skill can be checked by hand. It is not real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deskfund.skills.base import MarketData

FIXTURES = Path(__file__).parent / "fixtures"


def make_prices(close: np.ndarray | list[float], start: str = "2020-01-01", volume: float = 1e6) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    idx = pd.bdate_range(start, periods=len(close))
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": volume}, index=idx
    )


def from_returns(r: np.ndarray, start_price: float = 100.0) -> np.ndarray:
    return start_price * np.cumprod(np.r_[1.0, 1 + np.asarray(r)])


@pytest.fixture
def acme() -> MarketData:
    f = pd.read_csv(FIXTURES / "acme_fundamentals.csv", index_col=0, parse_dates=True)
    prices = make_prices(np.full(300, 24.0))
    return MarketData("ACME", prices=prices, fundamentals=f, meta={"market_cap": 2400.0, "shares": 100.0})


@pytest.fixture
def rising() -> MarketData:
    """Straight line from 100 to 399 over 300 days."""
    return MarketData("UP", prices=make_prices(np.arange(100, 400, dtype=float)))


@pytest.fixture
def noisy() -> MarketData:
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 600)
    return MarketData("NOISY", prices=make_prices(from_returns(r)))
