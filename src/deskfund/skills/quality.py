"""Quality skills: profitability, balance-sheet strength and earnings quality."""

from __future__ import annotations

from .base import MarketData, SkillResult, missing, ramp, safe_div, skill

F = ("fundamentals",)


def _avg(data: MarketData, col: str) -> float | None:
    """Average of the latest two annual values (falls back to the latest)."""
    a, b = data.fund(col), data.fund(col, 1)
    if a is None:
        return None
    return a if b is None else (a + b) / 2


@skill("quality", needs=F)
def roe(data: MarketData) -> SkillResult:
    """Return on equity: net income over average shareholders' equity.

    Above 20% scores well, below 5% poorly.
    """
    n = "roe"
    v = safe_div(data.fund("net_income"), _avg(data, "equity"))
    if v is None:
        return missing(n, "net income or equity")
    return SkillResult(n, v, f"ROE {v:.1%}", score=ramp(v, 0.05, 0.20))


@skill("quality", needs=F)
def roa(data: MarketData) -> SkillResult:
    """Return on assets: net income over average total assets. 10%+ is strong."""
    n = "roa"
    v = safe_div(data.fund("net_income"), _avg(data, "total_assets"))
    if v is None:
        return missing(n, "net income or assets")
    return SkillResult(n, v, f"ROA {v:.1%}", score=ramp(v, 0.01, 0.10))


@skill("quality", needs=F)
def roic(data: MarketData, tax_rate: float = 0.21) -> SkillResult:
    """Return on invested capital: after-tax EBIT over (debt + equity - cash).

    Above 15% suggests a moat, below 6% suggests value destruction.
    """
    n = "roic"
    ebit = data.fund("ebit")
    eq, debt, cash = data.fund("equity"), data.fund("total_debt") or 0.0, data.fund("cash") or 0.0
    if ebit is None or eq is None:
        return missing(n, "EBIT or equity")
    ic = eq + debt - cash
    if ic <= 0:
        return SkillResult(n, None, "invested capital not positive")
    v = ebit * (1 - tax_rate) / ic
    return SkillResult(n, v, f"ROIC {v:.1%} on invested capital {ic:,.0f}", score=ramp(v, 0.06, 0.15))


def _margin(data: MarketData, n: str, col: str, bad: float, good: float, label: str) -> SkillResult:
    v = safe_div(data.fund(col), data.fund("revenue"))
    if v is None:
        return missing(n, f"{col} or revenue")
    return SkillResult(n, v, f"{label} {v:.1%}", score=ramp(v, bad, good))


@skill("quality", needs=F)
def gross_margin(data: MarketData) -> SkillResult:
    """Gross profit over revenue. 60%+ scores well, under 20% poorly."""
    return _margin(data, "gross_margin", "gross_profit", 0.20, 0.60, "gross margin")


@skill("quality", needs=F)
def operating_margin(data: MarketData) -> SkillResult:
    """Operating income over revenue. 25%+ scores well, under 5% poorly."""
    return _margin(data, "operating_margin", "operating_income", 0.05, 0.25, "operating margin")


@skill("quality", needs=F)
def net_margin(data: MarketData) -> SkillResult:
    """Net income over revenue. 20%+ scores well, under 3% poorly."""
    return _margin(data, "net_margin", "net_income", 0.03, 0.20, "net margin")


@skill("quality", needs=F)
def piotroski_f_score(data: MarketData) -> SkillResult:
    """Piotroski F-score (0-9) from nine yes/no accounting tests on the last two years.

    Profitability: ROA > 0, CFO > 0, ROA rising, CFO > net income.
    Leverage/liquidity: long-term debt ratio falling, current ratio rising, no dilution.
    Efficiency: gross margin rising, asset turnover rising.
    """
    n = "piotroski_f_score"
    f = data.fund
    need = [
        "net_income",
        "total_assets",
        "operating_cash_flow",
        "current_assets",
        "current_liabilities",
        "revenue",
        "gross_profit",
    ]
    if any(f(c) is None or f(c, 1) is None for c in need):
        return missing(n, "two years of statements")
    ta0, ta1 = f("total_assets"), f("total_assets", 1)
    roa0, roa1 = f("net_income") / ta0, f("net_income", 1) / ta1
    cfo = f("operating_cash_flow")
    ltd0 = (f("long_term_debt") or 0.0) / ta0
    ltd1 = (f("long_term_debt", 1) or 0.0) / ta1
    cr0 = f("current_assets") / f("current_liabilities")
    cr1 = f("current_assets", 1) / f("current_liabilities", 1)
    sh0, sh1 = f("shares"), f("shares", 1)
    gm0 = f("gross_profit") / f("revenue")
    gm1 = f("gross_profit", 1) / f("revenue", 1)
    at0, at1 = f("revenue") / ta0, f("revenue", 1) / ta1
    tests = {
        "roa_positive": roa0 > 0,
        "cfo_positive": cfo > 0,
        "roa_rising": roa0 > roa1,
        "accruals": cfo / ta0 > roa0,
        "leverage_falling": ltd0 <= ltd1,
        "liquidity_rising": cr0 > cr1,
        "no_dilution": sh0 is None or sh1 is None or sh0 <= sh1,
        "margin_rising": gm0 > gm1,
        "turnover_rising": at0 > at1,
    }
    score = sum(tests.values())
    passed = [k for k, v in tests.items() if v]
    return SkillResult(
        n,
        float(score),
        f"F-score {score}/9 (passed: {', '.join(passed) or 'none'})",
        score=ramp(score, 2, 8),
        detail={k: float(v) for k, v in tests.items()},
    )


@skill("quality", needs=("fundamentals", "meta"))
def altman_z(data: MarketData) -> SkillResult:
    """Altman Z-score for distress risk (original manufacturing formula).

    Z = 1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MV/TL + 1.0 Sales/TA.
    Above 3 is the safe zone, below 1.8 the distress zone.
    """
    n = "altman_z"
    f = data.fund
    ta, tl = f("total_assets"), f("total_liabilities")
    ca, cl = f("current_assets"), f("current_liabilities")
    if not ta or not tl or ca is None or cl is None:
        return missing(n, "balance sheet")
    mv = data.meta.get("market_cap")
    if not mv:
        shares = data.meta.get("shares") or f("shares")
        mv = shares * float(data.close.iloc[-1]) if shares and not data.prices.empty else f("equity")
    if mv is None:
        return missing(n, "market value")
    z = (
        1.2 * (ca - cl) / ta
        + 1.4 * (f("retained_earnings") or 0.0) / ta
        + 3.3 * (f("ebit") or 0.0) / ta
        + 0.6 * mv / tl
        + 1.0 * (f("revenue") or 0.0) / ta
    )
    zone = "safe" if z > 3 else "grey" if z > 1.8 else "distress"
    return SkillResult(n, z, f"Altman Z {z:.2f} ({zone} zone)", score=ramp(z, 1.8, 3.0))


@skill("quality", needs=F)
def current_ratio(data: MarketData) -> SkillResult:
    """Current assets over current liabilities. Below 1 is tight, 1.5-3 comfortable."""
    n = "current_ratio"
    v = safe_div(data.fund("current_assets"), data.fund("current_liabilities"))
    if v is None:
        return missing(n, "current assets or liabilities")
    return SkillResult(n, v, f"current ratio {v:.2f}", score=ramp(v, 0.8, 1.8))


@skill("quality", needs=F)
def debt_to_equity(data: MarketData) -> SkillResult:
    """Total debt over shareholders' equity. Under 0.5 is conservative, over 2 is heavy."""
    n = "debt_to_equity"
    debt, eq = data.fund("total_debt"), data.fund("equity")
    if debt is None or eq is None:
        return missing(n, "debt or equity")
    if eq <= 0:
        return SkillResult(n, None, "equity not positive (buybacks or losses)", score=-0.3)
    v = debt / eq
    return SkillResult(n, v, f"debt/equity {v:.2f}", score=ramp(v, 2.0, 0.5))


@skill("quality", needs=F)
def interest_coverage(data: MarketData) -> SkillResult:
    """EBIT over interest expense. Over 10x is comfortable, under 2x is fragile."""
    n = "interest_coverage"
    ebit, ie = data.fund("ebit"), data.fund("interest_expense")
    if ebit is None:
        return missing(n, "EBIT")
    if not ie:
        return SkillResult(n, None, "no reported interest expense", score=0.5)
    v = ebit / abs(ie)
    return SkillResult(n, v, f"interest coverage {v:.1f}x", score=ramp(v, 2, 10))


@skill("quality", needs=F)
def accruals_ratio(data: MarketData) -> SkillResult:
    """(Net income - operating cash flow) / total assets. Low or negative means cash-backed earnings."""
    n = "accruals_ratio"
    ni, cfo, ta = data.fund("net_income"), data.fund("operating_cash_flow"), data.fund("total_assets")
    if ni is None or cfo is None or not ta:
        return missing(n, "net income, CFO or assets")
    v = (ni - cfo) / ta
    return SkillResult(n, v, f"accruals {v:+.1%} of assets", score=ramp(v, 0.10, -0.05))
