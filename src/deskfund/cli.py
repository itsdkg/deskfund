"""Command line: ``deskfund run | backtest | skills | serve``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .report import DISCLAIMER

PRESETS: dict[str, list[str]] = {
    # The nine original Select Sector SPDR ETFs (all trading since 1998): low survivorship bias.
    "sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"],
    # Ten large US stocks picked today: strong survivorship bias, shown for contrast.
    "megacaps": ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM", "JNJ", "XOM", "PG", "NVDA", "UNH"],
}


def _provider(args: argparse.Namespace):  # noqa: ANN202
    if args.offline:
        from .synthetic import SyntheticProvider

        return SyntheticProvider(start="2008-01-01", end="2026-10-30")
    from .data import YahooProvider

    return YahooProvider(Path(args.data_dir) / "cache")


def _tickers(raw: str | None, preset: str | None) -> list[str]:
    if raw:
        return [t.strip().upper() for t in raw.split(",") if t.strip()]
    return PRESETS[preset or "megacaps"]


def cmd_run(args: argparse.Namespace) -> int:
    from .agents import PMConfig, RiskLimits
    from .desk import Desk, DeskConfig
    from .journal import Journal
    from .llm import make_narrator

    tickers = _tickers(args.tickers, args.preset)
    cfg = DeskConfig(
        pm=PMConfig(max_names=args.max_names, min_score=args.min_score, sizing=args.sizing),
        limits=RiskLimits(max_weight=args.max_weight, vol_target=args.vol_target),
        use_news=not args.no_news,
    )
    data_dir = Path(args.data_dir)
    journal = Journal(data_dir / "journal.sqlite")
    desk = Desk(_provider(args), journal, cfg, make_narrator(args.llm), data_dir / "reports")
    res = desk.run(tickers, end=args.end)
    print(DISCLAIMER)
    print(f"run {res.run_id} as of {res.as_of}: paper equity ${res.equity:,.2f}")
    for th in sorted(res.theses.values(), key=lambda t: -t.score):
        w = res.targets.get(th.ticker, 0.0)
        print(f"  {th.ticker:<6} score {th.score:+.2f}  {th.stance:<10} target {w:6.1%}")
    for n in res.notes:
        print(f"  risk: {n}")
    print(f"report: {res.report_path}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from .backtest import Backtester, BacktestSpec, metrics_markdown, save_result

    tickers = _tickers(args.tickers, args.preset or ("sectors" if not args.tickers else None))
    spec = BacktestSpec(
        tickers=tickers,
        start=args.start,
        end=args.end,
        cost_bps=args.cost_bps,
        walk_forward=not args.no_walk_forward,
        label=args.label or (args.preset or "custom"),
    )
    bt = Backtester(_provider(args), spec)
    result = bt.run()
    path = save_result(result, Path(args.data_dir) / "backtests")
    print(DISCLAIMER)
    print(f"{spec.label}: {result['window']['first_day']} to {result['window']['last_day']}, {len(tickers)} tickers")
    print(metrics_markdown(result))
    if result["walk_forward_schedule"]:
        print("\nwalk-forward choices:")
        for p in result["walk_forward_schedule"]:
            c = p["config"]
            cfg = f"max_names={c['max_names']} min_score={c['min_score']} sizing={c['sizing']}"
            print(f"  {p['from']}..{p['to']}: {cfg} (train Sharpe {p['train_sharpe']})")
    print(f"saved: {path}")
    return 0


def cmd_skills(args: argparse.Namespace) -> int:
    from .skills import get_skill, list_skills, tool_schemas

    if args.json:
        print(json.dumps(tool_schemas(), indent=1))
        return 0
    if args.name:
        s = get_skill(args.name)
        print(f"{s.name}  [{s.group}]  needs: {', '.join(s.needs)}")
        if s.params:
            print("params: " + ", ".join(f"{k}={v}" for k, v in s.params.items()))
        print()
        print(s.doc)
        return 0
    specs = list_skills(args.group)
    group = None
    for s in specs:
        if s.group != group:
            group = s.group
            print(f"\n{group.upper()}")
        print(f"  {s.name:<24} {s.summary}")
    print(f"\n{len(specs)} skills")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .web.app import create_app

    print(DISCLAIMER)
    print(f"dashboard on http://{args.host}:{args.port}")
    uvicorn.run(create_app(Path(args.data_dir)), host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deskfund", description=f"AI research desk on a paper portfolio. {DISCLAIMER}")
    p.add_argument("--data-dir", default="data", help="cache, journal, reports (default: ./data)")
    p.add_argument("--offline", action="store_true", help="use deterministic synthetic data, no network")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="research, analyse and rebalance the paper portfolio")
    r.add_argument("--tickers", help="comma separated, e.g. AAPL,MSFT,NVDA")
    r.add_argument("--preset", choices=sorted(PRESETS))
    r.add_argument("--end", help="as-of date YYYY-MM-DD (default: latest)")
    r.add_argument("--max-names", type=int, default=5)
    r.add_argument("--min-score", type=float, default=0.0)
    r.add_argument(
        "--sizing", default="inverse_volatility", choices=["inverse_volatility", "risk_parity", "equal_weight"]
    )
    r.add_argument("--max-weight", type=float, default=0.25)
    r.add_argument("--vol-target", type=float, default=0.18)
    r.add_argument(
        "--llm",
        choices=["none", "auto", "ollama", "anthropic", "openai"],
        help="narration provider (default: $DESKFUND_LLM or none)",
    )
    r.add_argument("--no-news", action="store_true")
    r.set_defaults(fn=cmd_run)

    b = sub.add_parser("backtest", help="walk-forward backtest vs buy-and-hold SPY")
    b.add_argument("--tickers")
    b.add_argument("--preset", choices=sorted(PRESETS))
    b.add_argument("--start", default="2016-11-01")
    b.add_argument("--end", default="2026-10-30")
    b.add_argument("--cost-bps", type=float, default=10.0)
    b.add_argument("--no-walk-forward", action="store_true")
    b.add_argument("--label")
    b.set_defaults(fn=cmd_backtest)

    s = sub.add_parser("skills", help="list the skill library")
    s.add_argument("name", nargs="?", help="show one skill in full")
    s.add_argument("--group")
    s.add_argument("--json", action="store_true", help="print tool schemas")
    s.set_defaults(fn=cmd_skills)

    w = sub.add_parser("serve", help="local web dashboard")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8765)
    w.set_defaults(fn=cmd_serve)
    return p


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from a local .env without overriding the real environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if sep and key and not key.startswith("#") and value:
            os.environ.setdefault(key, value)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
