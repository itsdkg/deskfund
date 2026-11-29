"""Agents, paper book, journal, backtest, CLI, dashboard and LLM fallbacks (all offline)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from deskfund import llm
from deskfund.agents import AnalystAgent, PMConfig, PortfolioManager, RiskAgent, RiskLimits, slice_as_of
from deskfund.agents.research import ResearchAgent
from deskfund.backtest import Backtester, BacktestSpec, metrics_markdown
from deskfund.cli import main
from deskfund.desk import Desk
from deskfund.journal import Journal
from deskfund.paper import PaperPortfolio
from deskfund.synthetic import SyntheticProvider
from deskfund.web.app import create_app

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]


@pytest.fixture
def provider() -> SyntheticProvider:
    return SyntheticProvider(start="2012-01-01", end="2024-12-31")


def test_research_gathers_everything(provider):
    d = ResearchAgent(provider).gather(TICKERS, "2022-01-01", "2024-12-31")
    assert d.tickers == TICKERS
    md = d.items["AAA"]
    assert not md.fundamentals.empty and md.news and md.panel.shape[1] == 5
    assert d.as_of == pd.Timestamp("2024-12-31")


def test_slice_as_of_has_no_future_rows(provider):
    d = ResearchAgent(provider).gather(TICKERS, "2020-01-01")
    when = pd.Timestamp("2022-06-30")
    s = slice_as_of(d, when)
    assert all(md.prices.index.max() <= when for md in s.items.values())
    assert s.macro.index.max() < when
    assert all(md.fundamentals.empty for md in s.items.values())


def test_analyst_scores_and_writes(provider):
    d = ResearchAgent(provider).gather(["AAA"], "2021-01-01", "2024-12-31")
    th = AnalystAgent().analyze(d.items["AAA"])
    assert -1 <= th.score <= 1
    assert th.stance in {"overweight", "neutral", "avoid"}
    assert th.text.startswith("AAA: composite")
    assert set(th.group_scores) <= {"valuation", "quality", "growth", "momentum", "risk", "sentiment"}
    price_only = AnalystAgent(price_only=True).toolbox()
    assert {s.group for s in price_only} == {"momentum", "risk"}


def test_pm_and_risk_respect_limits(provider):
    d = ResearchAgent(provider).gather(TICKERS, "2021-01-01", "2024-12-31")
    theses = {t: AnalystAgent().analyze(md) for t, md in d.items.items()}
    for th in theses.values():
        th.score = 0.5  # force every name to qualify
    prop = PortfolioManager(PMConfig(max_names=3)).propose(theses, d.panel)
    assert len(prop.weights) == 3 and sum(prop.weights.values()) == pytest.approx(1.0)
    review = RiskAgent(RiskLimits(max_weight=0.2, vol_target=0.05)).review(prop.weights, theses, d.panel, -0.3)
    assert max(review.weights.values()) <= 0.2 + 1e-9
    assert review.exposure < 0.6
    assert any(n.startswith("DRAWDOWN") for n in review.notes)
    assert any(n.startswith("VOL") for n in review.notes)


def test_pm_stays_in_cash_when_nothing_qualifies(provider):
    d = ResearchAgent(provider).gather(TICKERS[:2], "2021-01-01", "2024-12-31")
    theses = {t: AnalystAgent().analyze(md) for t, md in d.items.items()}
    prop = PortfolioManager(PMConfig(min_score=2.0)).propose(theses, d.panel)
    assert prop.weights == {} and "cash" in prop.reasoning[-1]


def test_paper_portfolio_rebalance_and_costs():
    j = Journal(":memory:")
    book = PaperPortfolio(j, initial_cash=10_000, cost_bps=10)
    fills = book.rebalance({"X": 0.5, "Y": 0.25}, {"X": 100.0, "Y": 50.0})
    assert {f.ticker for f in fills} == {"X", "Y"}
    assert book.positions["X"] == pytest.approx(50.0)
    assert book.cash == pytest.approx(10_000 - 5_000 - 2_500 - 7.5)
    book.rebalance({}, {"X": 110.0, "Y": 50.0})
    assert book.positions == {}
    assert book.cash > 10_000 - 20  # gained on X, paid costs twice


def test_desk_run_writes_journal_and_report(provider, tmp_path):
    j = Journal(tmp_path / "j.sqlite")
    desk = Desk(provider, j, report_dir=tmp_path / "reports")
    res = desk.run(TICKERS, end="2024-12-31")
    assert res.report_path.exists()
    text = res.report_path.read_text()
    assert "Not investment advice" in text and "## Risk review" in text
    assert j.query("SELECT COUNT(*) n FROM skill_outputs")[0]["n"] > 5 * 40
    agents = {r["agent"] for r in j.query("SELECT DISTINCT agent FROM decisions")}
    assert agents == {"research", "analyst", "pm", "risk"}
    assert sum(res.targets.values()) <= 1.0 + 1e-9
    # second run reuses the same paper book
    res2 = desk.run(TICKERS, end="2024-12-31")
    assert res2.run_id == res.run_id + 1
    assert res2.equity == pytest.approx(res.equity, rel=0.01)


def test_backtest_runs_and_reports(provider):
    spec = BacktestSpec(TICKERS, "2022-01-01", "2024-12-31", train_months=12, label="t")
    result = Backtester(provider, spec).run()
    assert set(result["metrics"]) == {"agents_walk_forward", "agents_default", "equal_weight_universe", "buy_hold_SPY"}
    spy = result["metrics"]["buy_hold_SPY"]
    assert spy["beta"] == pytest.approx(1.0) and spy["avg_exposure"] > 0.95
    assert len(result["walk_forward_schedule"]) == 3
    assert "| agents_default |" in metrics_markdown(result)
    json.dumps(result)


def test_backtest_decisions_ignore_the_future(provider):
    spec = BacktestSpec(TICKERS, "2023-01-01", "2023-12-31", walk_forward=False)
    bt = Backtester(provider, spec)
    when = bt.rebalance_dates("2023-06-01", "2023-06-30")[0]
    before = {t: th.score for t, th in bt.snapshot(when).theses.items()}
    # corrupt everything after the decision date
    for md in bt.dossier.items.values():
        md.prices.loc[md.prices.index > when, "close"] *= 3.0
    bt.dossier.panel.loc[bt.dossier.panel.index > when] *= 3.0
    bt.snapshots.clear()
    after = {t: th.score for t, th in bt.snapshot(when).theses.items()}
    assert before == pytest.approx(after)


def test_cli_skills_and_offline_run(tmp_path, capsys):
    assert main(["skills"]) == 0
    assert "64 skills" in capsys.readouterr().out
    assert main(["skills", "altman_z"]) == 0
    assert "distress" in capsys.readouterr().out
    assert main(["--data-dir", str(tmp_path), "--offline", "run", "--tickers", "AAA,BBB,CCC"]) == 0
    out = capsys.readouterr().out
    assert "Not investment advice" in out and "paper equity" in out


def test_dashboard_api(provider, tmp_path):
    j = Journal(tmp_path / "journal.sqlite")
    Desk(provider, j, report_dir=tmp_path / "reports").run(TICKERS[:3], end="2024-12-31")
    client = TestClient(create_app(tmp_path))
    assert "deskfund" in client.get("/").text
    p = client.get("/api/portfolio").json()
    assert p["equity"] > 0 and isinstance(p["holdings"], list)
    jr = client.get("/api/journal").json()
    assert len(jr["theses"]) == 3
    assert client.get("/api/skills", params={"ticker": "AAA"}).json()["outputs"]
    assert len(client.get("/api/library").json()) == 64
    assert client.get("/api/backtests").json() == []


def test_llm_is_off_by_default(monkeypatch):
    monkeypatch.delenv("DESKFUND_LLM", raising=False)
    assert llm.make_narrator() is None
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "ollama_up", lambda host=None: False)
    assert llm.make_narrator("auto") is None
    assert llm.make_narrator("anthropic") is None


def test_llm_narration_failure_is_harmless(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(llm, "_post", boom)
    assert llm.Narrator("ollama", "llama3.2:3b").narrate("notes") is None
    monkeypatch.setattr(llm, "_post", lambda *a, **k: {"message": {"content": " Thesis. NEUTRAL "}})
    assert llm.Narrator("ollama", "llama3.2:3b").narrate("notes") == "Thesis. NEUTRAL"


def test_synthetic_data_is_deterministic():
    a = SyntheticProvider().prices(["ZZZ"], "2020-01-01")["ZZZ"]
    b = SyntheticProvider().prices(["ZZZ"], "2020-01-01")["ZZZ"]
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_narration_number_check():
    notes = "PG: composite +0.37. risk +0.54, sentiment +0.20, accruals -5.2% of assets."
    assert llm.unsupported_numbers("Risk is +0.54 and accruals -5.2%, composite 0.37.", notes) == []
    assert llm.unsupported_numbers("risk (-0.54) and margin 41%", notes) == ["-0.54", "41"]

    class Fake(llm.Narrator):
        def narrate(self, n):
            return "Sentiment -0.20."

    out = llm.checked_narration(Fake("ollama", "x"), notes)
    assert out.endswith("[check: numbers not in the source notes: -0.20]")
