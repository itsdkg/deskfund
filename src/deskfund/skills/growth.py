"""Growth skills: how fast revenue, earnings and cash flow are compounding."""

from __future__ import annotations

from .base import MarketData, SkillResult, missing, ramp, safe_div, skill

F = ("fundamentals",)


def _yoy(data: MarketData, col: str) -> float | None:
    a, b = data.fund(col), data.fund(col, 1)
    if a is None or b is None or b <= 0:
        return None
    return a / b - 1


@skill("growth", needs=F)
def revenue_growth(data: MarketData) -> SkillResult:
    """Year-over-year revenue growth of the latest fiscal year. 15%+ scores well."""
    n = "revenue_growth"
    g = _yoy(data, "revenue")
    if g is None:
        return missing(n, "two years of revenue")
    return SkillResult(n, g, f"revenue growth {g:+.1%} YoY", score=ramp(g, -0.05, 0.15))


@skill("growth", needs=F)
def eps_growth(data: MarketData) -> SkillResult:
    """Year-over-year diluted EPS growth. 15%+ scores well, shrinking EPS poorly."""
    n = "eps_growth"
    g = _yoy(data, "eps")
    if g is None:
        return missing(n, "two positive EPS values")
    return SkillResult(n, g, f"EPS growth {g:+.1%} YoY", score=ramp(g, -0.10, 0.15))


@skill("growth", needs=F)
def revenue_cagr(data: MarketData) -> SkillResult:
    """Compound annual revenue growth across all available years (usually 3-4)."""
    n = "revenue_cagr"
    rev = data.fundamentals.get("revenue")
    if rev is None:
        return missing(n, "revenue history")
    rev = rev.dropna()
    if len(rev) < 3 or rev.iloc[0] <= 0:
        return missing(n, "three years of revenue")
    years = len(rev) - 1
    g = (rev.iloc[-1] / rev.iloc[0]) ** (1 / years) - 1
    return SkillResult(n, g, f"revenue CAGR {g:+.1%} over {years}y", score=ramp(g, 0.0, 0.15))


@skill("growth", needs=F)
def fcf_growth(data: MarketData) -> SkillResult:
    """Year-over-year growth in free cash flow (only when last year was positive)."""
    n = "fcf_growth"
    g = _yoy(data, "free_cash_flow")
    if g is None:
        return missing(n, "two years of positive FCF")
    return SkillResult(n, g, f"FCF growth {g:+.1%} YoY", score=ramp(g, -0.15, 0.15))


@skill("growth", needs=F)
def margin_trend(data: MarketData) -> SkillResult:
    """Change in operating margin versus the prior year, in percentage points."""
    n = "margin_trend"
    m0 = safe_div(data.fund("operating_income"), data.fund("revenue"))
    m1 = safe_div(data.fund("operating_income", 1), data.fund("revenue", 1))
    if m0 is None or m1 is None:
        return missing(n, "two years of operating income")
    d = m0 - m1
    return SkillResult(n, d, f"operating margin {d * 100:+.1f} pp YoY", score=ramp(d, -0.03, 0.03))


@skill("growth", needs=F)
def sustainable_growth(data: MarketData) -> SkillResult:
    """Sustainable growth rate: ROE times the retention ratio (1 - payout).

    The pace a company can grow without new equity or extra leverage.
    """
    n = "sustainable_growth"
    ni, eq = data.fund("net_income"), data.fund("equity")
    if ni is None or not eq or eq <= 0 or ni <= 0:
        return missing(n, "positive net income and equity")
    payout = abs(data.fund("dividends_paid") or 0.0) / ni
    g = (ni / eq) * max(0.0, 1 - payout)
    return SkillResult(n, g, f"sustainable growth {g:.1%} (payout {payout:.0%})", score=ramp(g, 0.02, 0.15))
