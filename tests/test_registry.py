"""The library contract: exactly 64 documented skills, each with its own unit test."""

from __future__ import annotations

import ast
from pathlib import Path

from deskfund.skills import EXPECTED_SKILL_COUNT, GROUPS, REGISTRY, list_skills, tool_schemas
from deskfund.skills.base import MarketData, SkillResult

SKILL_TESTS = Path(__file__).parent / "skills"


def _test_names() -> set[str]:
    names = set()
    for path in SKILL_TESTS.glob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                names.add(node.name[5:])
    return names


def test_exactly_64_skills():
    assert len(REGISTRY) == EXPECTED_SKILL_COUNT == 64


def test_every_skill_has_a_unit_test():
    missing = sorted(set(REGISTRY) - _test_names())
    assert not missing, f"skills without test_<name>: {missing}"


def test_every_skill_is_documented_and_grouped():
    for s in list_skills():
        assert s.group in GROUPS
        assert len(s.summary) > 15, s.name
        assert s.summary.endswith((".", ")")), s.name


def test_every_group_is_used():
    assert {s.group for s in list_skills()} == set(GROUPS)


def test_uniform_interface_never_raises_on_empty_input():
    empty = MarketData("NONE")
    for s in list_skills():
        r = s(empty)
        assert isinstance(r, SkillResult)
        assert r.skill == s.name
        assert not r.ok


def test_tool_schemas():
    schemas = tool_schemas()
    assert len(schemas) == 64
    dcf = next(x for x in schemas if x["name"] == "dcf_lite")
    assert dcf["input_schema"]["properties"]["discount_rate"]["default"] == 0.09
