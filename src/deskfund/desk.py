"""The desk: Research -> Analyst -> Portfolio manager -> Risk -> paper book -> journal + report."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .agents import (
    AnalystAgent,
    Dossier,
    PMConfig,
    PortfolioManager,
    ResearchAgent,
    RiskAgent,
    RiskLimits,
    Thesis,
)
from .data import Provider, years_ago
from .journal import Journal
from .llm import Narrator, checked_narration
from .paper import PaperPortfolio
from .report import write_report
from .skills import get_skill


@dataclass
class DeskConfig:
    pm: PMConfig = field(default_factory=PMConfig)
    limits: RiskLimits = field(default_factory=RiskLimits)
    lookback_years: float = 3.5
    benchmark: str = "SPY"
    use_news: bool = True
    cost_bps: float = 5.0


@dataclass
class RunResult:
    run_id: int
    as_of: str
    theses: dict[str, Thesis]
    targets: dict[str, float]
    notes: list[str]
    fills: list[Any]
    equity: float
    report_path: Path | None


class Desk:
    def __init__(
        self,
        provider: Provider,
        journal: Journal,
        config: DeskConfig | None = None,
        narrator: Narrator | None = None,
        report_dir: str | Path = "data/reports",
    ) -> None:
        self.cfg = config or DeskConfig()
        self.journal = journal
        self.narrator = narrator
        self.report_dir = Path(report_dir)
        self.research = ResearchAgent(provider, benchmark=self.cfg.benchmark, use_news=self.cfg.use_news)
        self.analyst = AnalystAgent()
        self.pm = PortfolioManager(self.cfg.pm)
        self.risk = RiskAgent(self.cfg.limits)

    def run(self, tickers: list[str], end: str | None = None) -> RunResult:
        dossier = self.research.gather(tickers, years_ago(self.cfg.lookback_years, end), end)
        as_of = dossier.as_of.date().isoformat()
        j = self.journal
        run_id = j.start_run(
            as_of,
            "run",
            dossier.tickers,
            asdict(self.cfg),
            f"{self.narrator.provider}:{self.narrator.model}" if self.narrator else None,
        )
        for note in dossier.notes:
            j.log_decision(run_id, "research", note.split(":")[0], "GATHER", None, note)

        theses = self._analyze(run_id, dossier)

        book = PaperPortfolio(j, cost_bps=self.cfg.cost_bps)
        prices = {t: float(md.close.iloc[-1]) for t, md in dossier.items.items()}
        prices = self._held_prices(book, prices, dossier)
        equity_before = book.equity(prices)
        j.set_account("peak", max(j.get_account("peak", equity_before) or equity_before, equity_before))
        dd = book.drawdown(prices)

        proposal = self.pm.propose(theses, dossier.panel)
        for line in proposal.reasoning:
            j.log_decision(run_id, "pm", _ticker_of(line), "PROPOSE", proposal.weights.get(_ticker_of(line)), line)

        macro_md = next(iter(dossier.items.values()), None)
        review = self.risk.review(proposal.weights, theses, dossier.panel, dd, macro_md)
        for line in review.notes:
            j.log_decision(
                run_id, "risk", _ticker_of(line), line.split()[0], review.weights.get(_ticker_of(line)), line
            )
        for r in review.macro:
            j.log_skills(run_id, [("MACRO", r.skill, "macro", r.value, r.score, r.explanation)])

        fills = book.rebalance(review.weights, prices)
        for f in fills:
            j.log_trade(run_id, as_of, f.ticker, f.side, f.shares, f.price, f.cost)
            j.log_decision(
                run_id,
                "pm",
                f.ticker,
                f.side,
                review.weights.get(f.ticker, 0.0),
                f"paper {f.side} {f.shares:.2f} @ {f.price:.2f}",
            )
        equity = book.equity(prices)
        for t in book.positions:
            j.set_account(f"px:{t}", prices[t])
        j.log_equity(as_of, run_id, equity, book.cash)

        path = write_report(
            self.report_dir, run_id, as_of, theses, proposal, review, fills, equity, book.weights(prices), dossier.notes
        )
        return RunResult(run_id, as_of, theses, review.weights, review.notes, fills, equity, path)

    def _analyze(self, run_id: int, dossier: Dossier) -> dict[str, Thesis]:
        theses: dict[str, Thesis] = {}
        for t, md in dossier.items.items():
            th = self.analyst.analyze(md)
            k = get_skill("kelly_capped")(md)
            th.results.append(k)
            if self.narrator:
                th.narrative = checked_narration(self.narrator, th.text)
            theses[t] = th
            self.journal.log_skills(
                run_id,
                [(t, r.skill, get_skill(r.skill).group, r.value, r.score, r.explanation) for r in th.results],
            )
            self.journal.log_thesis(run_id, t, th.score, th.stance, th.text, th.narrative)
            self.journal.log_decision(run_id, "analyst", t, th.stance.upper(), None, th.text)
        if len(dossier.items) > 1:
            any_md = next(iter(dossier.items.values()))
            rows = []
            for name in ("risk_parity", "inverse_volatility", "correlation_clustering", "diversification_ratio"):
                r = get_skill(name)(any_md)
                rows.append(("PORTFOLIO", r.skill, "portfolio", r.value, r.score, r.explanation))
            self.journal.log_skills(run_id, rows)
        return theses

    def _held_prices(self, book: PaperPortfolio, prices: dict[str, float], dossier: Dossier) -> dict[str, float]:
        """Positions from earlier runs that are no longer in the ticker list still need a price."""
        missing = [t for t in book.positions if t not in prices]
        if missing:
            extra = self.research.provider.prices(missing, years_ago(0.1, None))
            for t, df in extra.items():
                prices[t] = float(df["close"].iloc[-1])
        return prices


def _ticker_of(line: str) -> str:
    parts = line.split()
    if len(parts) >= 2 and parts[1].rstrip(":").isupper() and parts[0].isupper():
        return parts[1].rstrip(":")
    return "-"
