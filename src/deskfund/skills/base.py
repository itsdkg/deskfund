"""Core types and the registry behind the skill library.

Every skill is a plain function ``fn(data: MarketData, **params) -> SkillResult``.
The ``@skill`` decorator records it in a global registry together with its
group, a one-line summary and whether it needs fundamentals, so agents can
discover skills and call them as tools.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

GROUPS: tuple[str, ...] = (
    "valuation",
    "quality",
    "growth",
    "momentum",
    "risk",
    "portfolio",
    "macro",
    "sentiment",
)


@dataclass
class MarketData:
    """Everything a skill may look at for one ticker on one date.

    Attributes:
        ticker: symbol the data belongs to.
        prices: daily OHLCV frame (columns ``open, high, low, close, volume``),
            ascending DatetimeIndex, adjusted for splits and dividends.
        fundamentals: annual statements, one row per fiscal year (ascending),
            standardised columns such as ``revenue`` or ``net_income``.
        meta: point values such as ``market_cap``, ``shares``, ``price``,
            ``dividend_per_share``.
        benchmark: daily close of the benchmark (SPY by default).
        panel: daily closes of the whole universe, used by portfolio skills.
        macro: daily FRED series (columns like ``DGS10``, ``T10Y2Y``).
        news: list of headline strings.
    """

    ticker: str
    prices: pd.DataFrame = field(default_factory=pd.DataFrame)
    fundamentals: pd.DataFrame = field(default_factory=pd.DataFrame)
    meta: dict[str, float] = field(default_factory=dict)
    benchmark: pd.Series | None = None
    panel: pd.DataFrame | None = None
    macro: pd.DataFrame | None = None
    news: list[str] = field(default_factory=list)

    @property
    def close(self) -> pd.Series:
        return self.prices["close"].dropna()

    @property
    def returns(self) -> pd.Series:
        return self.close.pct_change().dropna()

    def fund(self, column: str, offset: int = 0) -> float | None:
        """Value of a fundamentals column, ``offset`` years back from the latest."""
        if self.fundamentals.empty or column not in self.fundamentals:
            return None
        series = self.fundamentals[column].dropna()
        if len(series) <= offset:
            return None
        return float(series.iloc[-1 - offset])


@dataclass
class SkillResult:
    """Uniform output of every skill.

    ``value`` is the headline number (``None`` when inputs are missing).
    ``score`` is an optional directional view in [-1, 1] (positive = favourable).
    ``detail`` carries extra numbers, for example portfolio weights.
    """

    skill: str
    value: float | None
    explanation: str
    score: float | None = None
    detail: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.value is not None and not (isinstance(self.value, float) and math.isnan(self.value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "value": self.value,
            "score": self.score,
            "explanation": self.explanation,
            "detail": self.detail,
        }


SkillFn = Callable[..., SkillResult]


@dataclass(frozen=True)
class SkillSpec:
    name: str
    group: str
    summary: str
    doc: str
    needs: tuple[str, ...]
    fn: SkillFn

    def __call__(self, data: MarketData, **params: Any) -> SkillResult:
        try:
            return self.fn(data, **params)
        except (KeyError, ValueError, ZeroDivisionError, IndexError) as exc:
            return SkillResult(self.name, None, f"not computable: {exc}")

    @property
    def params(self) -> dict[str, Any]:
        sig = inspect.signature(self.fn)
        return {
            k: v.default for k, v in sig.parameters.items() if k != "data" and v.default is not inspect.Parameter.empty
        }


REGISTRY: dict[str, SkillSpec] = {}


def skill(group: str, needs: tuple[str, ...] = ("prices",)) -> Callable[[SkillFn], SkillFn]:
    """Register a function as a skill. The docstring's first line is its summary."""
    if group not in GROUPS:
        raise ValueError(f"unknown group {group}")

    def deco(fn: SkillFn) -> SkillFn:
        doc = inspect.getdoc(fn) or ""
        if not doc:
            raise ValueError(f"skill {fn.__name__} needs a docstring")
        if fn.__name__ in REGISTRY:
            raise ValueError(f"duplicate skill {fn.__name__}")
        REGISTRY[fn.__name__] = SkillSpec(
            name=fn.__name__,
            group=group,
            summary=doc.splitlines()[0],
            doc=doc,
            needs=needs,
            fn=fn,
        )
        return fn

    return deco


# ----------------------------------------------------------------- helpers


def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def ramp(x: float, bad: float, good: float) -> float:
    """Linear map so that ``bad`` -> -1 and ``good`` -> +1 (works if bad > good too)."""
    if good == bad:
        return 0.0
    return clip(-1.0 + 2.0 * (x - bad) / (good - bad))


def safe_div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0 or math.isnan(a) or math.isnan(b):
        return None
    return a / b


def missing(name: str, what: str) -> SkillResult:
    return SkillResult(name, None, f"missing input: {what}")


def require_history(data: MarketData, n: int) -> pd.Series:
    close = data.close
    if len(close) < n:
        raise ValueError(f"need {n} prices, have {len(close)}")
    return close


TRADING_DAYS = 252
