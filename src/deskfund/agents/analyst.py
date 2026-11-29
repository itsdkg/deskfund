"""Analyst agent: calls single-asset skills as tools and writes a thesis per ticker.

The default analyst is rule based: it averages skill scores inside each group,
blends the groups with fixed weights and turns the strongest and weakest
evidence into a short written thesis. An optional LLM can rewrite that thesis
as prose (see :mod:`deskfund.llm`), but it never changes the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..skills import list_skills
from ..skills.base import MarketData, SkillResult, SkillSpec

DEFAULT_GROUP_WEIGHTS: dict[str, float] = {
    "valuation": 0.20,
    "quality": 0.20,
    "growth": 0.10,
    "momentum": 0.30,
    "risk": 0.15,
    "sentiment": 0.05,
}

# Skills an analyst runs per ticker. Portfolio and macro skills belong to the PM and risk desks.
SINGLE_ASSET_GROUPS = tuple(DEFAULT_GROUP_WEIGHTS)


@dataclass
class Thesis:
    ticker: str
    score: float
    stance: str
    group_scores: dict[str, float]
    results: list[SkillResult]
    text: str
    narrative: str | None = None

    def result(self, name: str) -> SkillResult | None:
        return next((r for r in self.results if r.skill == name), None)


@dataclass
class AnalystAgent:
    group_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_GROUP_WEIGHTS))
    price_only: bool = False
    overweight_at: float = 0.15
    avoid_at: float = -0.15

    def toolbox(self) -> list[SkillSpec]:
        specs = [s for s in list_skills() if s.group in SINGLE_ASSET_GROUPS and s.group in self.group_weights]
        if self.price_only:
            specs = [s for s in specs if set(s.needs) <= {"prices", "benchmark"}]
        return specs

    def analyze(self, data: MarketData) -> Thesis:
        results = [spec(data) for spec in self.toolbox()]
        by_group: dict[str, list[float]] = {}
        group_of = {s.name: s.group for s in self.toolbox()}
        for r in results:
            if r.score is not None and not np.isnan(r.score):
                by_group.setdefault(group_of[r.skill], []).append(r.score)
        group_scores = {g: float(np.mean(v)) for g, v in by_group.items()}
        wsum = sum(self.group_weights[g] for g in group_scores)
        score = sum(self.group_weights[g] * s for g, s in group_scores.items()) / wsum if wsum else 0.0
        stance = "overweight" if score >= self.overweight_at else "avoid" if score <= self.avoid_at else "neutral"
        return Thesis(
            data.ticker,
            float(score),
            stance,
            group_scores,
            results,
            self._write(data.ticker, score, stance, group_scores, results),
        )

    @staticmethod
    def _write(ticker: str, score: float, stance: str, groups: dict[str, float], results: list[SkillResult]) -> str:
        scored = [r for r in results if r.score is not None]
        pros = sorted((r for r in scored if r.score > 0.25), key=lambda r: -r.score)[:3]
        cons = sorted((r for r in scored if r.score < -0.25), key=lambda r: r.score)[:3]
        g = ", ".join(f"{k} {v:+.2f}" for k, v in sorted(groups.items(), key=lambda kv: -kv[1]))
        lines = [f"{ticker}: composite {score:+.2f}, stance {stance.upper()}. Group scores: {g}."]
        if pros:
            lines.append("For: " + "; ".join(r.explanation for r in pros) + ".")
        if cons:
            lines.append("Against: " + "; ".join(r.explanation for r in cons) + ".")
        skipped = sum(1 for r in results if not r.ok)
        if skipped:
            lines.append(f"{skipped} of {len(results)} skills had insufficient data.")
        return " ".join(lines)
