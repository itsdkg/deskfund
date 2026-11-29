"""Research agent: gathers prices, statements, macro and news into MarketData bundles."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from ..data import Provider
from ..skills.base import MarketData

log = logging.getLogger(__name__)


@dataclass
class Dossier:
    """All research for one run: per-ticker data plus shared context."""

    as_of: pd.Timestamp
    items: dict[str, MarketData]
    benchmark: pd.Series
    panel: pd.DataFrame
    macro: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    @property
    def tickers(self) -> list[str]:
        return list(self.items)


@dataclass
class ResearchAgent:
    provider: Provider
    benchmark: str = "SPY"
    use_fundamentals: bool = True
    use_news: bool = True

    def gather(self, tickers: list[str], start: str, end: str | None = None) -> Dossier:
        prices = self.provider.prices(sorted(set(tickers) | {self.benchmark}), start, end)
        if self.benchmark not in prices:
            raise RuntimeError(f"benchmark {self.benchmark} has no data")
        bench = prices[self.benchmark]["close"]
        try:
            macro = self.provider.macro(start, end)
        except Exception as exc:  # macro is optional context
            log.warning("macro unavailable: %s", exc)
            macro = pd.DataFrame()
        notes: list[str] = []
        items: dict[str, MarketData] = {}
        for t in tickers:
            if t not in prices or prices[t].empty:
                notes.append(f"{t}: no price data, skipped")
                continue
            fund = self.provider.fundamentals(t) if self.use_fundamentals else pd.DataFrame()
            meta = self.provider.meta(t) if self.use_fundamentals else {}
            news = self.provider.news(t) if self.use_news else []
            items[t] = MarketData(
                ticker=t, prices=prices[t], fundamentals=fund, meta=meta, benchmark=bench, macro=macro, news=news
            )
            notes.append(f"{t}: {len(prices[t])} price rows, {len(fund)} annual statements, {len(news)} headlines")
        panel = pd.DataFrame({t: d.prices["close"] for t, d in items.items()}).sort_index()
        for d in items.values():
            d.panel = panel
        as_of = panel.index[-1] if not panel.empty else pd.Timestamp(bench.index[-1])
        return Dossier(as_of=as_of, items=items, benchmark=bench, panel=panel, macro=macro, notes=notes)


def slice_as_of(d: Dossier, when: pd.Timestamp, lookback: int = 800, macro_lag_days: int = 1) -> Dossier:
    """Point-in-time view: only rows dated on or before ``when``.

    Macro series are lagged by ``macro_lag_days`` because FRED values are
    published after the observation date. Fundamentals are dropped on
    purpose: yfinance only exposes the latest statements, so using them in
    a historical simulation would leak the future.
    """
    when = pd.Timestamp(when)
    panel = d.panel.loc[:when].iloc[-lookback:]
    bench = d.benchmark.loc[:when].iloc[-lookback:]
    macro = d.macro.loc[: when - pd.Timedelta(days=macro_lag_days)] if not d.macro.empty else d.macro
    items = {}
    for t, md in d.items.items():
        p = md.prices.loc[:when].iloc[-lookback:]
        if len(p) < 60:
            continue
        items[t] = MarketData(ticker=t, prices=p, benchmark=bench, panel=panel[list(d.items)], macro=macro)
    sub_panel = panel[list(items)] if items else panel.iloc[:, :0]
    for md in items.values():
        md.panel = sub_panel
    return Dossier(as_of=when, items=items, benchmark=bench, panel=sub_panel, macro=macro)
