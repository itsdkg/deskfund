"""Valuation skills: what you pay relative to what the business produces."""

from __future__ import annotations

import math

from .base import MarketData, SkillResult, missing, ramp, skill

F = ("fundamentals", "meta")


def _market_cap(data: MarketData) -> float | None:
    mc = data.meta.get("market_cap")
    if mc:
        return float(mc)
    shares = data.meta.get("shares") or data.fund("shares")
    if shares and not data.prices.empty:
        return float(shares) * float(data.close.iloc[-1])
    return None


def _enterprise_value(data: MarketData) -> float | None:
    mc = _market_cap(data)
    if mc is None:
        return None
    debt = data.fund("total_debt") or 0.0
    cash = data.fund("cash") or 0.0
    return mc + debt - cash


def _price(data: MarketData) -> float | None:
    if not data.prices.empty:
        return float(data.close.iloc[-1])
    return data.meta.get("price")


@skill("valuation", needs=F)
def pe_ratio(data: MarketData) -> SkillResult:
    """Trailing price to earnings: market cap divided by last annual net income.

    Score is favourable below 15x and unfavourable above 35x. Negative earnings
    give no ratio and a mildly negative score.
    """
    n = "pe_ratio"
    mc, ni = _market_cap(data), data.fund("net_income")
    if mc is None or ni is None:
        return missing(n, "market cap or net income")
    if ni <= 0:
        return SkillResult(n, None, "earnings are negative, P/E undefined", score=-0.5)
    pe = mc / ni
    return SkillResult(n, pe, f"P/E {pe:.1f}x on trailing net income", score=ramp(pe, 35, 15))


@skill("valuation", needs=F)
def earnings_yield(data: MarketData) -> SkillResult:
    """EBIT over enterprise value, the inverse of EV/EBIT (Greenblatt style).

    Above 8% scores well, below 2% scores poorly.
    """
    n = "earnings_yield"
    ev, ebit = _enterprise_value(data), data.fund("ebit")
    if ev is None or ebit is None or ev <= 0:
        return missing(n, "EV or EBIT")
    ey = ebit / ev
    return SkillResult(n, ey, f"EBIT/EV {ey:.1%}", score=ramp(ey, 0.02, 0.08))


@skill("valuation", needs=F)
def ev_ebitda(data: MarketData) -> SkillResult:
    """Enterprise value over EBITDA. Below 8x is cheap, above 20x is rich."""
    n = "ev_ebitda"
    ev, ebitda = _enterprise_value(data), data.fund("ebitda")
    if ev is None or ebitda is None:
        return missing(n, "EV or EBITDA")
    if ebitda <= 0:
        return SkillResult(n, None, "EBITDA negative", score=-0.5)
    x = ev / ebitda
    return SkillResult(n, x, f"EV/EBITDA {x:.1f}x", score=ramp(x, 20, 8))


@skill("valuation", needs=F)
def ev_sales(data: MarketData) -> SkillResult:
    """Enterprise value over revenue. Below 1.5x scores well, above 8x poorly."""
    n = "ev_sales"
    ev, rev = _enterprise_value(data), data.fund("revenue")
    if ev is None or not rev:
        return missing(n, "EV or revenue")
    x = ev / rev
    return SkillResult(n, x, f"EV/Sales {x:.1f}x", score=ramp(x, 8, 1.5))


@skill("valuation", needs=F)
def peg_ratio(data: MarketData) -> SkillResult:
    """P/E divided by trailing annual EPS growth (in percent).

    Uses the compound growth rate of EPS over the available years. PEG near 1
    or lower is the classic "growth at a reasonable price" zone.
    """
    n = "peg_ratio"
    pe = pe_ratio(data).value
    eps = data.fundamentals.get("eps")
    if pe is None or eps is None:
        return missing(n, "P/E or EPS history")
    eps = eps.dropna()
    if len(eps) < 2 or eps.iloc[0] <= 0 or eps.iloc[-1] <= 0:
        return missing(n, "two positive EPS values")
    years = len(eps) - 1
    g = (eps.iloc[-1] / eps.iloc[0]) ** (1 / years) - 1
    if g <= 0:
        return SkillResult(n, None, f"EPS growth {g:.1%} is not positive", score=-0.5)
    peg = pe / (g * 100)
    return SkillResult(n, peg, f"PEG {peg:.2f} (P/E {pe:.1f}, EPS CAGR {g:.1%})", score=ramp(peg, 3, 0.8))


@skill("valuation", needs=F)
def fcf_yield(data: MarketData) -> SkillResult:
    """Free cash flow over market cap. 6% or more scores well, under 1% poorly."""
    n = "fcf_yield"
    mc = _market_cap(data)
    fcf = data.fund("free_cash_flow")
    if fcf is None:
        ocf, capex = data.fund("operating_cash_flow"), data.fund("capex")
        if ocf is not None and capex is not None:
            fcf = ocf - abs(capex)
    if mc is None or fcf is None:
        return missing(n, "market cap or free cash flow")
    y = fcf / mc
    return SkillResult(n, y, f"FCF yield {y:.1%}", score=ramp(y, 0.01, 0.06))


@skill("valuation", needs=F)
def price_to_book(data: MarketData) -> SkillResult:
    """Market cap over shareholders' equity. Under 1.5x cheap, over 10x rich."""
    n = "price_to_book"
    mc, eq = _market_cap(data), data.fund("equity")
    if mc is None or eq is None:
        return missing(n, "market cap or equity")
    if eq <= 0:
        return SkillResult(n, None, "book equity is negative", score=-0.3)
    x = mc / eq
    return SkillResult(n, x, f"P/B {x:.1f}x", score=ramp(x, 10, 1.5))


@skill("valuation", needs=F)
def price_to_sales(data: MarketData) -> SkillResult:
    """Market cap over revenue. Under 1x cheap, over 10x rich."""
    n = "price_to_sales"
    mc, rev = _market_cap(data), data.fund("revenue")
    if mc is None or not rev:
        return missing(n, "market cap or revenue")
    x = mc / rev
    return SkillResult(n, x, f"P/S {x:.1f}x", score=ramp(x, 10, 1))


@skill("valuation", needs=F)
def graham_number(data: MarketData) -> SkillResult:
    """Benjamin Graham's fair value ceiling: sqrt(22.5 * EPS * book value per share).

    The value is the Graham number; the score compares it with the price
    (price below the number is favourable).
    """
    n = "graham_number"
    eps = data.fund("eps")
    eq = data.fund("equity")
    shares = data.meta.get("shares") or data.fund("shares")
    price = _price(data)
    if eps is None or eq is None or not shares or price is None:
        return missing(n, "EPS, equity, shares or price")
    bvps = eq / shares
    if eps <= 0 or bvps <= 0:
        return SkillResult(n, None, "EPS or book value not positive", score=-0.5)
    g = math.sqrt(22.5 * eps * bvps)
    ratio = price / g
    return SkillResult(n, g, f"Graham number {g:.2f} vs price {price:.2f} ({ratio:.1f}x)", score=ramp(ratio, 4, 0.8))


@skill("valuation", needs=F)
def dcf_lite(
    data: MarketData,
    growth_years: int = 5,
    discount_rate: float = 0.09,
    terminal_growth: float = 0.025,
    max_growth: float = 0.15,
) -> SkillResult:
    """Two-stage discounted cash flow per share from trailing free cash flow.

    Stage one grows FCF at its historical CAGR (capped at ``max_growth``, floored
    at 0) for ``growth_years``; stage two is a Gordon terminal value. The score
    reflects the margin of safety between intrinsic value and price.
    """
    n = "dcf_lite"
    fcf_hist = data.fundamentals.get("free_cash_flow")
    shares = data.meta.get("shares") or data.fund("shares")
    price = _price(data)
    if fcf_hist is None or not shares or price is None:
        return missing(n, "FCF history, shares or price")
    fcf_hist = fcf_hist.dropna()
    if fcf_hist.empty or fcf_hist.iloc[-1] <= 0:
        return SkillResult(n, None, "latest FCF not positive", score=-0.5)
    g = 0.0
    if len(fcf_hist) >= 2 and fcf_hist.iloc[0] > 0:
        g = (fcf_hist.iloc[-1] / fcf_hist.iloc[0]) ** (1 / (len(fcf_hist) - 1)) - 1
    g = min(max(g, 0.0), max_growth)
    fcf = float(fcf_hist.iloc[-1])
    pv = 0.0
    for t in range(1, growth_years + 1):
        fcf *= 1 + g
        pv += fcf / (1 + discount_rate) ** t
    tv = fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv += tv / (1 + discount_rate) ** growth_years
    per_share = pv / shares
    mos = per_share / price - 1
    return SkillResult(
        n,
        per_share,
        f"DCF value {per_share:.2f}/share at {g:.1%} growth, {mos:+.0%} vs price",
        score=ramp(mos, -0.5, 0.3),
        detail={"growth": g, "margin_of_safety": mos},
    )


@skill("valuation", needs=F)
def dividend_yield(data: MarketData) -> SkillResult:
    """Cash dividends paid over market cap. Informational: score only rewards 2-6%."""
    n = "dividend_yield"
    mc = _market_cap(data)
    div = data.fund("dividends_paid")
    if mc is None:
        return missing(n, "market cap")
    y = abs(div or 0.0) / mc
    score = 0.3 if 0.02 <= y <= 0.06 else 0.0
    return SkillResult(n, y, f"dividend yield {y:.2%}", score=score)
