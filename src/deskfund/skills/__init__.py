"""The deskfund skill library: 64 small finance functions with one interface."""

from __future__ import annotations

from typing import Any

from . import growth, macro, momentum, portfolio, quality, risk, sentiment, valuation  # noqa: F401
from .base import GROUPS, REGISTRY, MarketData, SkillResult, SkillSpec

EXPECTED_SKILL_COUNT = 64


def list_skills(group: str | None = None) -> list[SkillSpec]:
    specs = sorted(REGISTRY.values(), key=lambda s: (GROUPS.index(s.group), s.name))
    return [s for s in specs if group is None or s.group == group]


def get_skill(name: str) -> SkillSpec:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown skill '{name}'") from exc


def run_skill(name: str, data: MarketData, **params: Any) -> SkillResult:
    return get_skill(name)(data, **params)


def tool_schemas() -> list[dict[str, Any]]:
    """Describe every skill as a JSON tool definition (for LLM tool use or UIs)."""
    out = []
    for s in list_skills():
        props = {
            k: {"type": "number" if isinstance(v, float) else "integer", "default": v} for k, v in s.params.items()
        }
        out.append(
            {
                "name": s.name,
                "description": f"[{s.group}] {s.summary}",
                "input_schema": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}, **props},
                    "required": ["ticker"],
                },
            }
        )
    return out


__all__ = [
    "EXPECTED_SKILL_COUNT",
    "GROUPS",
    "MarketData",
    "REGISTRY",
    "SkillResult",
    "SkillSpec",
    "get_skill",
    "list_skills",
    "run_skill",
    "tool_schemas",
]
