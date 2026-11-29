"""Walk-forward backtest of the agent pipeline against buy-and-hold baselines.

Honesty rules baked in:

* Decisions on day ``d`` only see data dated ``<= d`` (macro lagged one day).
* Orders fill at the *next* day's close, with a flat cost in basis points on turnover.
* Fundamentals and news are excluded: free sources only expose today's
  statements and headlines, which would leak the future into the past.
* Idle cash earns the 3-month T-bill rate (FRED DTB3, lagged), as it would in a real account.
* Walk-forward tuning picks PM settings on the trailing ``train_months`` only
  and applies them to the next ``retune_months``; reported metrics cover the
  out-of-sample window alone.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agents import AnalystAgent, PMConfig, PortfolioManager, ResearchAgent, RiskAgent, RiskLimits, Thesis, slice_as_of
from .agents.research import Dossier
from .data import Provider
from .skills.base import TRADING_DAYS, MarketData


@dataclass
class Snapshot:
    """What the desk knew at one rebalance date."""

    date: pd.Timestamp
    theses: dict[str, Thesis]
    panel: pd.DataFrame
    macro_md: MarketData | None


@dataclass
class BacktestSpec:
    tickers: list[str]
    start: str
    end: str
    benchmark: str = "SPY"
    cost_bps: float = 10.0
    train_months: int = 36
    retune_months: int = 12
    walk_forward: bool = True
    label: str = "custom"


@dataclass
class Metrics:
    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    avg_exposure: float
    turnover: float
    beta: float
    months_beating_benchmark: float

    def row(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class SimResult:
    equity: pd.Series
    exposure: pd.Series
    turnover: float
    weights: dict[pd.Timestamp, dict[str, float]] = field(default_factory=dict)


GRID: dict[str, list[Any]] = {
    "max_names": [3, 5, 8],
    "min_score": [-0.1, 0.0, 0.15],
    "sizing": ["inverse_volatility", "risk_parity"],
}


def grid_configs() -> list[PMConfig]:
    keys = list(GRID)
    return [PMConfig(**dict(zip(keys, vals, strict=True))) for vals in itertools.product(*GRID.values())]


class Backtester:
    def __init__(self, provider: Provider, spec: BacktestSpec, limits: RiskLimits | None = None) -> None:
        self.spec = spec
        self.limits = limits or RiskLimits()
        warm_years = (spec.train_months / 12 if spec.walk_forward else 0) + 3.5
        data_start = (pd.Timestamp(spec.start) - pd.DateOffset(days=int(365.25 * warm_years))).date().isoformat()
        research = ResearchAgent(provider, benchmark=spec.benchmark, use_fundamentals=False, use_news=False)
        self.dossier: Dossier = research.gather(spec.tickers, data_start, spec.end)
        self.analyst = AnalystAgent(price_only=True)
        closes = self.dossier.panel.copy()
        closes[spec.benchmark] = self.dossier.benchmark
        self.closes = closes.sort_index().ffill()
        self.returns = self.closes.pct_change().fillna(0.0)
        self.days = self.closes.index
        rf = self.dossier.macro.get("DTB3") if not self.dossier.macro.empty else None
        if rf is not None:
            rf = rf.reindex(self.days, method="ffill").shift(1).fillna(0.0) / 100 / TRADING_DAYS
        self.rf = rf if rf is not None else pd.Series(0.0, index=self.days)
        self.snapshots: dict[pd.Timestamp, Snapshot] = {}

    # ----------------------------------------------------------- snapshots
    def rebalance_dates(self, start: str | pd.Timestamp, end: str | pd.Timestamp) -> list[pd.Timestamp]:
        d = self.days[(self.days >= pd.Timestamp(start)) & (self.days <= pd.Timestamp(end))]
        s = pd.Series(d, index=d)
        return list(s.groupby([d.year, d.month]).max())

    def snapshot(self, when: pd.Timestamp) -> Snapshot:
        if when not in self.snapshots:
            sub = slice_as_of(self.dossier, when)
            theses = {t: self.analyst.analyze(md) for t, md in sub.items.items()}
            macro_md = next(iter(sub.items.values()), None)
            self.snapshots[when] = Snapshot(when, theses, sub.panel, macro_md)
        return self.snapshots[when]

    # ----------------------------------------------------------- simulation
    def simulate(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        choose: Any,
        record: bool = False,
    ) -> SimResult:
        """Run the book from ``start`` to ``end``.

        ``choose(snapshot, drawdown) -> weights`` is called at each month end;
        the result is executed at the next day's close.
        """
        cols = [c for c in self.closes.columns if c != self.spec.benchmark] + [self.spec.benchmark]
        col_ix = {c: i for i, c in enumerate(cols)}
        R = self.returns[cols].to_numpy()
        rf = self.rf.to_numpy()
        days = self.days
        i0 = days.searchsorted(pd.Timestamp(start))
        i1 = days.searchsorted(pd.Timestamp(end), side="right")
        rebal = set(self.rebalance_dates(days[i0], days[i1 - 1])) | {days[i0]}
        h = np.zeros(len(cols))
        cash, peak = 1.0, 1.0
        pending: np.ndarray | None = None
        eq_path, ex_path, traded = [], [], 0.0
        weights_log: dict[pd.Timestamp, dict[str, float]] = {}
        bps = self.spec.cost_bps / 1e4
        for k in range(i0, i1):
            if k > i0:
                h *= 1 + R[k]
                cash *= 1 + rf[k]
            eq = h.sum() + cash
            if pending is not None:
                target = pending * eq
                turn = np.abs(target - h).sum()
                eq -= turn * bps
                traded += turn / eq
                h = pending * eq
                cash = eq - h.sum()
                pending = None
            peak = max(peak, eq)
            day = days[k]
            if day in rebal and k + 1 < i1:
                w = choose(self.snapshot(day), eq / peak - 1)
                vec = np.zeros(len(cols))
                for t, x in w.items():
                    vec[col_ix[t]] = x
                pending = vec
                if record:
                    weights_log[day] = {t: round(float(x), 4) for t, x in w.items() if x > 0}
            eq_path.append(eq)
            ex_path.append(h.sum() / eq if eq else 0.0)
        idx = days[i0:i1]
        years = max(len(idx) / TRADING_DAYS, 1e-9)
        return SimResult(pd.Series(eq_path, idx), pd.Series(ex_path, idx), traded / years, weights_log)

    def agent_policy(self, cfg: PMConfig) -> Any:
        pm, risk = PortfolioManager(cfg), RiskAgent(self.limits)

        def choose(s: Snapshot, dd: float) -> dict[str, float]:
            prop = pm.propose(s.theses, s.panel)
            return risk.review(prop.weights, s.theses, s.panel, dd, s.macro_md).weights

        return choose

    @staticmethod
    def equal_weight_policy(s: Snapshot, dd: float) -> dict[str, float]:
        names = list(s.theses)
        return {t: 1 / len(names) for t in names} if names else {}

    def benchmark_policy(self, s: Snapshot, dd: float) -> dict[str, float]:
        return {self.spec.benchmark: 1.0}

    # ---------------------------------------------------------- walk-forward
    def walk_forward(self) -> tuple[SimResult, list[dict[str, Any]]]:
        spec = self.spec
        start, end = pd.Timestamp(spec.start), pd.Timestamp(spec.end)
        periods = []
        p = start
        while p < end:
            q = min(p + pd.DateOffset(months=spec.retune_months) - pd.Timedelta(days=1), end)
            periods.append((p, q))
            p = q + pd.Timedelta(days=1)
        schedule: list[dict[str, Any]] = []
        chosen: dict[pd.Timestamp, PMConfig] = {}
        configs = grid_configs()
        for p, q in periods:
            train_start = p - pd.DateOffset(months=spec.train_months)
            best, best_sharpe = PMConfig(), -math.inf
            for cfg in configs:
                sim = self.simulate(train_start, p - pd.Timedelta(days=1), self.agent_policy(cfg))
                sh = _sharpe(sim.equity, self.rf)
                if sh > best_sharpe:
                    best, best_sharpe = cfg, sh
            schedule.append(
                {
                    "from": p.date().isoformat(),
                    "to": q.date().isoformat(),
                    "config": asdict(best),
                    "train_sharpe": round(best_sharpe, 3),
                }
            )
            for d in [*self.rebalance_dates(p, q), self.days[self.days.searchsorted(p)]]:
                chosen.setdefault(d, best)
        policies: dict[int, Any] = {}
        for c in chosen.values():
            policies.setdefault(id(c), self.agent_policy(c))

        def choose(s: Snapshot, dd: float) -> dict[str, float]:
            return policies[id(chosen[s.date])](s, dd)

        return self.simulate(start, end, choose, record=True), schedule

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        spec = self.spec
        start, end = pd.Timestamp(spec.start), pd.Timestamp(spec.end)
        sims: dict[str, SimResult] = {}
        schedule: list[dict[str, Any]] = []
        if spec.walk_forward:
            sims["agents_walk_forward"], schedule = self.walk_forward()
        sims["agents_default"] = self.simulate(start, end, self.agent_policy(PMConfig()), record=True)
        sims["equal_weight_universe"] = self.simulate(start, end, self.equal_weight_policy)
        sims[f"buy_hold_{spec.benchmark}"] = self.simulate(start, end, self.benchmark_policy)
        bench = sims[f"buy_hold_{spec.benchmark}"].equity
        metrics = {k: compute_metrics(v, bench, self.rf).row() for k, v in sims.items()}
        first, last = bench.index[0].date().isoformat(), bench.index[-1].date().isoformat()
        eq = pd.DataFrame({k: v.equity for k, v in sims.items()})
        return {
            "label": spec.label,
            "spec": asdict(spec),
            "window": {"first_day": first, "last_day": last},
            "data_source": "yfinance adjusted daily closes; FRED DGS10, T10Y2Y, BAA10Y, VIXCLS, DTB3",
            "metrics": metrics,
            "walk_forward_schedule": schedule,
            "equity_weekly": {
                "dates": [d.date().isoformat() for d in eq.resample("W-FRI").last().index],
                **{k: [round(x, 5) for x in eq[k].resample("W-FRI").last().ffill()] for k in eq},
            },
            "last_weights": {
                k: {str(d.date()): w for d, w in list(v.weights.items())[-1:]} for k, v in sims.items() if v.weights
            },
        }


def _sharpe(equity: pd.Series, rf: pd.Series) -> float:
    r = equity.pct_change().dropna()
    if len(r) < 20:
        return -math.inf
    ex = r - rf.reindex(r.index).fillna(0.0)
    sd = ex.std()
    return float(ex.mean() / sd * math.sqrt(TRADING_DAYS)) if sd else 0.0


def compute_metrics(sim: SimResult, bench: pd.Series, rf: pd.Series) -> Metrics:
    eq = sim.equity
    r = eq.pct_change().dropna()
    years = (len(eq) - 1) / TRADING_DAYS
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    cagr = float((1 + total) ** (1 / years) - 1) if years > 0 else 0.0
    vol = float(r.std() * math.sqrt(TRADING_DAYS))
    ex = r - rf.reindex(r.index).fillna(0.0)
    down = math.sqrt(float((np.minimum(ex, 0) ** 2).mean()))
    sortino = float(ex.mean() / down * math.sqrt(TRADING_DAYS)) if down else 0.0
    mdd = float((eq / eq.cummax() - 1).min())
    rb = bench.pct_change().dropna()
    both = pd.concat([r, rb], axis=1, join="inner").dropna()
    beta = float(both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var()) if len(both) > 2 else 0.0
    m = eq.resample("ME").last().pct_change().dropna()
    mb = bench.resample("ME").last().pct_change().dropna()
    beat = float((m > mb.reindex(m.index)).mean()) if len(m) else 0.0
    return Metrics(
        total_return=round(total, 4),
        cagr=round(cagr, 4),
        volatility=round(vol, 4),
        sharpe=round(_sharpe(eq, rf), 3),
        sortino=round(sortino, 3),
        max_drawdown=round(mdd, 4),
        calmar=round(cagr / abs(mdd), 3) if mdd else 0.0,
        avg_exposure=round(float(sim.exposure.mean()), 3),
        turnover=round(sim.turnover, 2),
        beta=round(beta, 3),
        months_beating_benchmark=round(beat, 3),
    )


def save_result(result: dict[str, Any], out_dir: str | Path = "data/backtests") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['label']}.json"
    path.write_text(json.dumps(result, indent=1))
    return path


def metrics_markdown(result: dict[str, Any]) -> str:
    cols = [
        ("cagr", "CAGR", "{:.1%}"),
        ("volatility", "Vol", "{:.1%}"),
        ("sharpe", "Sharpe", "{:.2f}"),
        ("sortino", "Sortino", "{:.2f}"),
        ("max_drawdown", "Max DD", "{:.1%}"),
        ("calmar", "Calmar", "{:.2f}"),
        ("beta", "Beta", "{:.2f}"),
        ("avg_exposure", "Avg exposure", "{:.0%}"),
        ("turnover", "Turnover/yr", "{:.1f}x"),
        ("months_beating_benchmark", "Months > bench", "{:.0%}"),
    ]
    head = "| Strategy | Total | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|---:|" + "---:|" * len(cols)
    rows = [head, sep]
    for name, m in result["metrics"].items():
        rows.append(
            f"| {name} | {m['total_return']:.0%} | " + " | ".join(fmt.format(m[k]) for k, _, fmt in cols) + " |"
        )
    return "\n".join(rows)
