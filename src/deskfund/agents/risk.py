"""Risk agent: vets the PM's proposal against hard limits before anything is "traded".

Checks, in order:
1. Vetoes: names in Altman distress or with extreme tail risk are removed.
2. Per-name cap (``max_weight``), excess goes to cash.
3. Volatility target: gross exposure is scaled so estimated portfolio vol stays
   at or below ``vol_target``.
4. Drawdown guard: if the paper portfolio is more than ``drawdown_limit`` below
   its peak, exposure is cut by ``drawdown_cut``.
5. Macro regime: a hostile regime (average macro score below ``macro_floor``)
   trims exposure by ``macro_cut``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..skills import get_skill, list_skills
from ..skills.base import TRADING_DAYS, MarketData, SkillResult
from ..skills.portfolio import shrunk_cov
from .analyst import Thesis


@dataclass
class RiskLimits:
    max_weight: float = 0.25
    vol_target: float = 0.18
    drawdown_limit: float = 0.15
    drawdown_cut: float = 0.5
    max_cvar: float = 0.08
    macro_floor: float = -0.3
    macro_cut: float = 0.75


@dataclass
class RiskReview:
    weights: dict[str, float]
    notes: list[str]
    vetoed: list[str] = field(default_factory=list)
    est_vol: float = 0.0
    exposure: float = 0.0
    macro: list[SkillResult] = field(default_factory=list)


def cap_weights(w: dict[str, float], cap: float) -> dict[str, float]:
    """Clip weights at ``cap``. Excess is not redistributed: it stays in cash."""
    return {k: min(v, cap) for k, v in w.items()}


def portfolio_vol(w: dict[str, float], panel: pd.DataFrame, window: int = 126) -> float:
    names = [k for k, v in w.items() if v > 0 and k in panel]
    if not names:
        return 0.0
    r = panel[names].pct_change().iloc[-window:].dropna()
    if len(r) < 20:
        return 0.0
    cov = shrunk_cov(r)
    x = np.array([w[k] for k in names])
    return float(math.sqrt(max(x @ cov @ x, 0.0) * TRADING_DAYS))


@dataclass
class RiskAgent:
    limits: RiskLimits = field(default_factory=RiskLimits)

    def macro_view(self, md: MarketData | None) -> tuple[float, list[SkillResult]]:
        if md is None:
            return 0.0, []
        res = [s(md) for s in list_skills("macro")]
        scores = [r.score for r in res if r.score is not None and r.ok]
        return (float(np.mean(scores)) if scores else 0.0), res

    def vet(self, thesis: Thesis) -> str | None:
        z = thesis.result("altman_z")
        if z is not None and z.ok and z.value < 1.8:
            return f"Altman Z {z.value:.2f} in distress zone"
        cv = thesis.result("cvar_historical")
        if cv is not None and cv.ok and cv.value > self.limits.max_cvar:
            return f"CVaR {cv.value:.1%} above limit {self.limits.max_cvar:.0%}"
        return None

    def review(
        self,
        proposal: dict[str, float],
        theses: dict[str, Thesis],
        panel: pd.DataFrame,
        drawdown: float = 0.0,
        macro_md: MarketData | None = None,
    ) -> RiskReview:
        lim = self.limits
        notes: list[str] = []
        vetoed = []
        w = dict(proposal)
        for t in list(w):
            reason = self.vet(theses[t]) if t in theses else None
            if reason:
                vetoed.append(t)
                notes.append(f"VETO {t}: {reason}")
                w.pop(t)
        capped = cap_weights(w, lim.max_weight)
        for t in w:
            if capped[t] < w[t] - 1e-9:
                notes.append(f"CAP {t}: {w[t]:.1%} -> {capped[t]:.1%} (max {lim.max_weight:.0%} per name)")
        w = capped
        vol = portfolio_vol(w, panel)
        if vol > lim.vol_target > 0:
            s = lim.vol_target / vol
            w = {k: v * s for k, v in w.items()}
            notes.append(f"VOL est. {vol:.1%} above target {lim.vol_target:.0%}, exposure x{s:.2f}")
        if drawdown < -lim.drawdown_limit:
            w = {k: v * lim.drawdown_cut for k, v in w.items()}
            notes.append(
                f"DRAWDOWN paper book {drawdown:.1%} beyond -{lim.drawdown_limit:.0%}, exposure x{lim.drawdown_cut:.2f}"
            )
        mscore, mres = self.macro_view(macro_md)
        if mres and mscore < lim.macro_floor:
            w = {k: v * lim.macro_cut for k, v in w.items()}
            notes.append(
                f"MACRO regime score {mscore:+.2f} below {lim.macro_floor:+.2f}, exposure x{lim.macro_cut:.2f}"
            )
        elif mres:
            notes.append(f"MACRO regime score {mscore:+.2f}, no change")
        kelly = get_skill("kelly_capped")
        for t in w:
            if t not in panel:
                continue
            k = kelly(MarketData(t, prices=panel[[t]].rename(columns={t: "close"})))
            if k.ok and k.value == 0:
                notes.append(f"NOTE {t}: half-Kelly sizes to zero (trailing edge negative)")
        final_vol = portfolio_vol(w, panel)
        exposure = float(sum(w.values()))
        notes.append(f"FINAL gross exposure {exposure:.0%}, est. vol {final_vol:.1%}, cash {1 - exposure:.0%}")
        return RiskReview(w, notes, vetoed, final_vol, exposure, mres)
