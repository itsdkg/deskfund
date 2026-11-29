"""Data access: yfinance prices and statements, FRED macro series, all cached on disk.

Nothing here talks to a broker. Downloads are cached under ``data/cache`` so
repeated runs are fast and reproducible; tests never touch the network and use
:class:`deskfund.synthetic.SyntheticProvider` instead.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import pandas as pd

log = logging.getLogger(__name__)

FRED_SERIES = ("DGS10", "T10Y2Y", "BAA10Y", "VIXCLS", "DTB3")

# yfinance statement row -> deskfund column. The first match wins.
FUNDAMENTAL_MAP: dict[str, tuple[str, ...]] = {
    "revenue": ("Total Revenue", "Operating Revenue"),
    "gross_profit": ("Gross Profit",),
    "operating_income": ("Operating Income", "Total Operating Income As Reported"),
    "ebit": ("EBIT",),
    "ebitda": ("EBITDA", "Normalized EBITDA"),
    "net_income": ("Net Income", "Net Income Common Stockholders"),
    "eps": ("Diluted EPS", "Basic EPS"),
    "interest_expense": ("Interest Expense", "Interest Expense Non Operating"),
    "total_assets": ("Total Assets",),
    "total_liabilities": ("Total Liabilities Net Minority Interest",),
    "current_assets": ("Current Assets",),
    "current_liabilities": ("Current Liabilities",),
    "equity": ("Stockholders Equity", "Common Stock Equity"),
    "long_term_debt": ("Long Term Debt", "Long Term Debt And Capital Lease Obligation"),
    "total_debt": ("Total Debt",),
    "cash": ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"),
    "retained_earnings": ("Retained Earnings",),
    "shares": ("Ordinary Shares Number", "Share Issued", "Diluted Average Shares"),
    "operating_cash_flow": ("Operating Cash Flow",),
    "capex": ("Capital Expenditure",),
    "free_cash_flow": ("Free Cash Flow",),
    "dividends_paid": ("Cash Dividends Paid", "Common Stock Dividend Paid"),
}


class Provider(Protocol):
    def prices(self, tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]: ...
    def fundamentals(self, ticker: str) -> pd.DataFrame: ...
    def meta(self, ticker: str) -> dict[str, float]: ...
    def macro(self, start: str, end: str | None = None) -> pd.DataFrame: ...
    def news(self, ticker: str) -> list[str]: ...


def standardise_statements(*frames: pd.DataFrame) -> pd.DataFrame:
    """Turn yfinance statements (rows = items, columns = dates) into one tidy frame."""
    merged = pd.concat([f for f in frames if f is not None and not f.empty], axis=0)
    merged = merged[~merged.index.duplicated()]
    out = {}
    for col, names in FUNDAMENTAL_MAP.items():
        for name in names:
            if name in merged.index:
                out[col] = pd.to_numeric(merged.loc[name], errors="coerce")
                break
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df.dropna(how="all")


def tidy_prices(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df]
    return df[keep].dropna(subset=["close"]).sort_index()


@dataclass
class YahooProvider:
    """yfinance + FRED with a CSV/JSON cache. ``max_age_hours`` controls refreshes."""

    cache_dir: Path = Path("data/cache")
    max_age_hours: float = 12.0

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- caching
    def _fresh(self, path: Path) -> bool:
        return path.exists() and (time.time() - path.stat().st_mtime) < self.max_age_hours * 3600

    # --------------------------------------------------------------- prices
    def prices(self, tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        todo = []
        for t in tickers:
            path = self.cache_dir / f"prices_{t}.csv"
            if self._fresh(path):
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                if not df.empty and df.index[0] <= pd.Timestamp(start) + timedelta(days=7):
                    out[t] = df
                    continue
            todo.append(t)
        if todo:
            import yfinance as yf

            raw = yf.download(todo, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
            for t in todo:
                try:
                    sub = (
                        raw[t]
                        if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.get_level_values(0)
                        else raw
                    )
                    df = tidy_prices(sub)
                except (KeyError, ValueError):
                    df = pd.DataFrame()
                if df.empty:
                    log.warning("no price data for %s", t)
                    continue
                df.to_csv(self.cache_dir / f"prices_{t}.csv")
                out[t] = df
        if end is not None:
            out = {t: df.loc[:end] for t, df in out.items()}
        return {t: df.loc[start:] for t, df in out.items()}

    # --------------------------------------------------------- fundamentals
    def fundamentals(self, ticker: str) -> pd.DataFrame:
        path = self.cache_dir / f"fund_{ticker}.csv"
        if self._fresh(path):
            return pd.read_csv(path, index_col=0, parse_dates=True)
        import yfinance as yf

        try:
            tk = yf.Ticker(ticker)
            df = standardise_statements(tk.income_stmt, tk.balance_sheet, tk.cashflow)
        except Exception as exc:  # yfinance raises many types on bad tickers or rate limits
            log.warning("fundamentals failed for %s: %s", ticker, exc)
            df = pd.DataFrame()
        df.to_csv(path)
        return df

    def meta(self, ticker: str) -> dict[str, float]:
        path = self.cache_dir / f"meta_{ticker}.json"
        if self._fresh(path):
            return json.loads(path.read_text())
        import yfinance as yf

        meta: dict[str, float] = {}
        try:
            info = yf.Ticker(ticker).info
            for src, dst in (("marketCap", "market_cap"), ("sharesOutstanding", "shares")):
                if isinstance(info.get(src), (int, float)):
                    meta[dst] = float(info[src])
        except Exception as exc:
            log.warning("meta failed for %s: %s", ticker, exc)
        path.write_text(json.dumps(meta))
        return meta

    def news(self, ticker: str) -> list[str]:
        path = self.cache_dir / f"news_{ticker}.json"
        if self._fresh(path):
            return json.loads(path.read_text())
        import yfinance as yf

        titles: list[str] = []
        try:
            for item in yf.Ticker(ticker).news or []:
                title = (item.get("content") or {}).get("title") or item.get("title")
                if title:
                    titles.append(str(title))
        except Exception as exc:
            log.warning("news failed for %s: %s", ticker, exc)
        path.write_text(json.dumps(titles))
        return titles

    # ---------------------------------------------------------------- macro
    def macro(self, start: str, end: str | None = None) -> pd.DataFrame:
        frames = []
        for sid in FRED_SERIES:
            path = self.cache_dir / f"fred_{sid}.csv"
            if not self._fresh(path):
                url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "deskfund/0.1"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        path.write_bytes(resp.read())
                except OSError as exc:
                    log.warning("FRED %s failed: %s", sid, exc)
                    if not path.exists():
                        continue
            df = pd.read_csv(path, index_col=0, parse_dates=True, na_values=".")
            frames.append(pd.to_numeric(df.iloc[:, 0], errors="coerce").rename(sid))
        if not frames:
            return pd.DataFrame()
        m = pd.concat(frames, axis=1).sort_index().ffill()
        return m.loc[start:end] if end else m.loc[start:]


def today() -> str:
    return date.today().isoformat()


def years_ago(n: float, ref: str | None = None) -> str:
    d = datetime.fromisoformat(ref) if ref else datetime.now()
    return (d - timedelta(days=int(365.25 * n))).date().isoformat()
