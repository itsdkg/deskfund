"""Sentiment skill: a transparent word-list score over recent headlines.

This is deliberately simple and auditable. It is optional: with no headlines
the skill returns no value and agents ignore it.
"""

from __future__ import annotations

import re

from .base import MarketData, SkillResult, clip, missing, skill

POSITIVE = frozenset(
    [
        "beat",
        "beats",
        "record",
        "surge",
        "surges",
        "soar",
        "soars",
        "jump",
        "jumps",
        "rally",
        "rallies",
        "upgrade",
        "upgraded",
        "strong",
        "growth",
        "profit",
        "profits",
        "gain",
        "gains",
        "raise",
        "raised",
        "raises",
        "outperform",
        "bullish",
        "boost",
        "boosts",
        "expands",
        "expansion",
        "wins",
        "win",
        "approval",
        "approved",
        "buyback",
        "dividend",
        "tops",
        "exceed",
        "exceeds",
        "rebound",
        "rebounds",
        "high",
        "highs",
        "optimistic",
    ]
)
NEGATIVE = frozenset(
    [
        "miss",
        "misses",
        "plunge",
        "plunges",
        "drop",
        "drops",
        "fall",
        "falls",
        "slump",
        "slumps",
        "downgrade",
        "downgraded",
        "weak",
        "loss",
        "losses",
        "cut",
        "cuts",
        "lawsuit",
        "probe",
        "investigation",
        "recall",
        "bearish",
        "warn",
        "warns",
        "warning",
        "layoffs",
        "decline",
        "declines",
        "underperform",
        "fraud",
        "fine",
        "fined",
        "delay",
        "delays",
        "halt",
        "halts",
        "crash",
        "crashes",
        "low",
        "lows",
        "concern",
        "concerns",
        "risk",
        "risks",
        "antitrust",
        "tariff",
        "tariffs",
    ]
)
NEGATORS = frozenset({"no", "not", "never", "without", "fails", "failed"})
_WORD = re.compile(r"[a-z']+")


def headline_score(text: str) -> float:
    """Net polarity of one headline in [-1, 1]; a negator flips the next sentiment word."""
    words = _WORD.findall(text.lower())
    total, hits, flip = 0, 0, False
    for w in words:
        if w in NEGATORS:
            flip = True
            continue
        s = 1 if w in POSITIVE else -1 if w in NEGATIVE else 0
        if s:
            total += -s if flip else s
            hits += 1
        flip = False
    return 0.0 if hits == 0 else total / hits


@skill("sentiment", needs=("news",))
def headline_sentiment(data: MarketData) -> SkillResult:
    """Average word-list polarity of recent news headlines (-1 to 1).

    Only a weak, noisy signal; its weight in the analyst is small on purpose.
    """
    n = "headline_sentiment"
    if not data.news:
        return missing(n, "headlines")
    scores = [headline_score(h) for h in data.news]
    v = sum(scores) / len(scores)
    pos = sum(s > 0 for s in scores)
    neg = sum(s < 0 for s in scores)
    return SkillResult(
        n, v, f"{len(scores)} headlines: {pos} positive, {neg} negative, mean {v:+.2f}", score=clip(v) * 0.5
    )
