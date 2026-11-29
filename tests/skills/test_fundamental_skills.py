"""Valuation, quality and growth skills, checked against hand-computed ACME numbers."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from deskfund.skills import run_skill
from deskfund.skills.base import MarketData

approx = pytest.approx


# ------------------------------------------------------------------ valuation
def test_pe_ratio(acme):
    r = run_skill("pe_ratio", acme)
    assert r.value == approx(20.0)
    assert -1 <= r.score <= 1
    acme.fundamentals.loc[acme.fundamentals.index[-1], "net_income"] = -5
    assert run_skill("pe_ratio", acme).value is None


def test_earnings_yield(acme):
    # EV = 2400 + 380 - 180 = 2600
    assert run_skill("earnings_yield", acme).value == approx(176 / 2600)


def test_ev_ebitda(acme):
    assert run_skill("ev_ebitda", acme).value == approx(2600 / 230)


def test_ev_sales(acme):
    assert run_skill("ev_sales", acme).value == approx(2600 / 1100)


def test_peg_ratio(acme):
    g = (1.2 / 0.81) ** 0.5 - 1
    assert run_skill("peg_ratio", acme).value == approx(20 / (g * 100))


def test_fcf_yield(acme):
    assert run_skill("fcf_yield", acme).value == approx(0.05)
    acme.fundamentals = acme.fundamentals.drop(columns="free_cash_flow")
    assert run_skill("fcf_yield", acme).value == approx((160 - 40) / 2400)


def test_price_to_book(acme):
    assert run_skill("price_to_book", acme).value == approx(2.0)


def test_price_to_sales(acme):
    assert run_skill("price_to_sales", acme).value == approx(2400 / 1100)


def test_graham_number(acme):
    r = run_skill("graham_number", acme)
    assert r.value == approx(18.0)  # sqrt(22.5 * 1.2 * 12)
    assert "24.00" in r.explanation


def test_dcf_lite(acme):
    r = run_skill("dcf_lite", acme)
    g, fcf, pv = 0.15, 120.0, 0.0  # historical FCF CAGR 22% is capped at 15%
    for t in range(1, 6):
        fcf *= 1 + g
        pv += fcf / 1.09**t
    pv += fcf * 1.025 / (0.09 - 0.025) / 1.09**5
    assert r.value == approx(pv / 100)
    assert r.detail["growth"] == approx(0.15)


def test_dividend_yield(acme):
    assert run_skill("dividend_yield", acme).value == approx(0.01)


# -------------------------------------------------------------------- quality
def test_roe(acme):
    assert run_skill("roe", acme).value == approx(120 / 1100)


def test_roa(acme):
    assert run_skill("roa", acme).value == approx(120 / 2100)


def test_roic(acme):
    assert run_skill("roic", acme).value == approx(176 * 0.79 / 1400)


def test_gross_margin(acme):
    assert run_skill("gross_margin", acme).value == approx(0.42)


def test_operating_margin(acme):
    assert run_skill("operating_margin", acme).value == approx(0.16)


def test_net_margin(acme):
    assert run_skill("net_margin", acme).value == approx(120 / 1100)


def test_piotroski_f_score(acme):
    r = run_skill("piotroski_f_score", acme)
    assert r.value == 8  # every test passes except asset turnover (flat at 0.5)
    assert r.detail["turnover_rising"] == 0.0


def test_altman_z(acme):
    z = 1.2 * 300 / 2200 + 1.4 * 600 / 2200 + 3.3 * 176 / 2200 + 0.6 * 2400 / 1000 + 1100 / 2200
    r = run_skill("altman_z", acme)
    assert r.value == approx(z)
    assert "grey" in r.explanation


def test_current_ratio(acme):
    assert run_skill("current_ratio", acme).value == approx(1.75)


def test_debt_to_equity(acme):
    assert run_skill("debt_to_equity", acme).value == approx(380 / 1200)


def test_interest_coverage(acme):
    assert run_skill("interest_coverage", acme).value == approx(16.0)


def test_accruals_ratio(acme):
    assert run_skill("accruals_ratio", acme).value == approx((120 - 160) / 2200)


# --------------------------------------------------------------------- growth
def test_revenue_growth(acme):
    assert run_skill("revenue_growth", acme).value == approx(0.10)


def test_eps_growth(acme):
    assert run_skill("eps_growth", acme).value == approx(0.20)


def test_revenue_cagr(acme):
    assert run_skill("revenue_cagr", acme).value == approx((1100 / 900) ** 0.5 - 1)


def test_fcf_growth(acme):
    assert run_skill("fcf_growth", acme).value == approx(0.20)


def test_margin_trend(acme):
    assert run_skill("margin_trend", acme).value == approx(0.01)


def test_sustainable_growth(acme):
    assert run_skill("sustainable_growth", acme).value == approx(0.1 * 0.8)


# --------------------------------------------------------------- missing data
@pytest.mark.parametrize(
    "name",
    ["pe_ratio", "ev_ebitda", "roe", "roic", "piotroski_f_score", "altman_z", "revenue_growth", "dcf_lite"],
)
def test_fundamental_skills_degrade_without_statements(name):
    md = MarketData("EMPTY", prices=pd.DataFrame({"close": [1.0, 2.0]}))
    r = run_skill(name, md)
    assert r.value is None or math.isnan(r.value)
    assert r.explanation
