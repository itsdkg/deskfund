"""Portfolio manager: turns theses into target weights on the paper book.

Selection: keep names whose composite score clears ``min_score``, best
``max_names`` first. Sizing: a base allocation from a portfolio skill
(inverse volatility by default, risk parity optional) tilted toward higher
conviction. The Risk agent then reviews the proposal.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..skills import get_skill
from ..skills.base import MarketData
from .analyst import Thesis


@dataclass
class PMConfig:
    max_names: int = 5
    min_score: float = 0.0
    sizing: str = "inverse_volatility"  # or "risk_parity" / "equal_weight"
    tilt: float = 1.0


@dataclass
class Proposal:
    weights: dict[str, float]
    reasoning: list[str]


@dataclass
class PortfolioManager:
    config: PMConfig

    def propose(self, theses: dict[str, Thesis], panel: pd.DataFrame) -> Proposal:
        c = self.config
        ranked = sorted(theses.values(), key=lambda t: -t.score)
        picks = [t for t in ranked if t.score > c.min_score][: c.max_names]
        why = [
            "Ranking: " + ", ".join(f"{t.ticker} {t.score:+.2f}" for t in ranked),
        ]
        if not picks:
            why.append(f"No name clears the {c.min_score:+.2f} hurdle: stay in cash.")
            return Proposal({}, why)
        names = [t.ticker for t in picks]
        skipped = [t.ticker for t in ranked if t.ticker not in names]
        if skipped:
            why.append("Not selected: " + ", ".join(skipped) + f" (below hurdle or outside top {c.max_names}).")
        if len(names) == 1:
            base = {names[0]: 1.0}
        else:
            md = MarketData("PANEL", panel=panel[names])
            res = get_skill(c.sizing)(md)
            base = res.detail or {n: 1 / len(names) for n in names}
            why.append(f"Base sizing via {c.sizing}: {res.explanation}")
        raw = {n: base.get(n, 0.0) * max(0.0, 1 + c.tilt * theses[n].score) for n in names}
        tot = sum(raw.values()) or 1.0
        w = {n: v / tot for n, v in raw.items()}
        for n in names:
            why.append(f"BUY-TILT {n} -> {w[n]:.1%} (score {theses[n].score:+.2f}, base {base.get(n, 0):.1%})")
        return Proposal(w, why)
