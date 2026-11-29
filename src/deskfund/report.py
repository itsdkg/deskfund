"""Markdown daily report for a desk run."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agents import Proposal, RiskReview, Thesis

DISCLAIMER = "For research and education. Not investment advice. Paper portfolio only, no real orders."


def write_report(
    out_dir: Path,
    run_id: int,
    as_of: str,
    theses: dict[str, Thesis],
    proposal: Proposal,
    review: RiskReview,
    fills: list[Any],
    equity: float,
    weights: dict[str, float],
    research_notes: list[str],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    L: list[str] = [f"# deskfund daily report: {as_of} (run {run_id})", "", f"> {DISCLAIMER}", ""]
    L += ["## Paper book", "", f"Equity: **${equity:,.2f}**", ""]
    if weights:
        L += ["| Ticker | Weight |", "|---|---:|"]
        L += [f"| {t} | {w:.1%} |" for t, w in sorted(weights.items(), key=lambda kv: -kv[1])]
        L.append(f"| cash | {1 - sum(weights.values()):.1%} |")
    else:
        L.append("All cash.")
    L += ["", "## Trades (paper)", ""]
    if fills:
        L += ["| Side | Ticker | Shares | Price | Cost |", "|---|---|---:|---:|---:|"]
        L += [f"| {f.side} | {f.ticker} | {f.shares:,.2f} | {f.price:,.2f} | {f.cost:,.2f} |" for f in fills]
    else:
        L.append("No trades.")
    L += ["", "## Analyst theses", ""]
    L += ["| Ticker | Score | Stance | " + " | ".join(_groups(theses)) + " |"]
    L += ["|---|---:|---|" + "---:|" * len(_groups(theses))]
    for th in sorted(theses.values(), key=lambda t: -t.score):
        gs = " | ".join(f"{th.group_scores.get(g, float('nan')):+.2f}" for g in _groups(theses))
        L.append(f"| {th.ticker} | {th.score:+.2f} | {th.stance} | {gs} |")
    L.append("")
    for th in sorted(theses.values(), key=lambda t: -t.score):
        L += [f"### {th.ticker}", "", th.text, ""]
        if th.narrative:
            L += [f"*LLM narration:* {th.narrative}", ""]
    L += ["## Portfolio manager", ""] + [f"- {x}" for x in proposal.reasoning]
    L += ["", "## Risk review", ""] + [f"- {x}" for x in review.notes]
    if review.macro:
        L += ["", "### Macro backdrop", ""] + [f"- {r.skill}: {r.explanation}" for r in review.macro]
    L += ["", "## Research log", ""] + [f"- {x}" for x in research_notes] + [""]
    path = out_dir / f"{as_of}-run{run_id}.md"
    path.write_text("\n".join(L))
    return path


def _groups(theses: dict[str, Thesis]) -> list[str]:
    seen: list[str] = []
    for th in theses.values():
        for g in th.group_scores:
            if g not in seen:
                seen.append(g)
    return seen
