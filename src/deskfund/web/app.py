"""Local read-only dashboard over the journal and saved backtests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from ..journal import Journal
from ..skills import list_skills

STATIC = Path(__file__).parent / "static"


def create_app(data_dir: Path = Path("data")) -> FastAPI:
    app = FastAPI(title="deskfund", docs_url=None, redoc_url=None)
    journal = Journal(data_dir / "journal.sqlite")
    bt_dir = data_dir / "backtests"

    def run_id(rid: int | None) -> int:
        r = rid or journal.latest_run_id()
        if r is None:
            raise HTTPException(404, "no runs yet: try `deskfund run`")
        return r

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        return journal.query("SELECT id, ts, as_of, kind, tickers, narrator FROM runs ORDER BY id DESC LIMIT 50")

    @app.get("/api/portfolio")
    def portfolio() -> dict[str, Any]:
        rid = journal.latest_run_id()
        pos = journal.positions()
        prices = {
            r["key"][3:]: r["value"] for r in journal.query("SELECT key, value FROM account WHERE key LIKE 'px:%'")
        }
        eq = journal.query("SELECT as_of, equity, cash FROM equity ORDER BY rowid")
        last = eq[-1] if eq else {"equity": journal.get_account("cash", 0.0), "cash": journal.get_account("cash", 0.0)}
        holdings = []
        for t, s in sorted(pos.items()):
            px = prices.get(t)
            value = s * px if px else None
            holdings.append(
                {
                    "ticker": t,
                    "shares": s,
                    "price": px,
                    "value": value,
                    "weight": value / last["equity"] if value else None,
                }
            )
        return {
            "equity": last["equity"],
            "cash": last["cash"],
            "initial": journal.get_account("initial"),
            "last_run": rid,
            "holdings": holdings,
            "equity_curve": eq,
        }

    @app.get("/api/journal")
    def decisions(rid: int | None = None) -> dict[str, Any]:
        r = run_id(rid)
        return {
            "run": journal.query("SELECT * FROM runs WHERE id=?", (r,))[0],
            "theses": journal.query(
                "SELECT ticker, score, stance, text, narrative FROM theses WHERE run_id=? ORDER BY score DESC", (r,)
            ),
            "decisions": journal.query(
                "SELECT agent, ticker, action, weight, reasoning FROM decisions WHERE run_id=? ORDER BY rowid", (r,)
            ),
            "trades": journal.query("SELECT * FROM trades WHERE run_id=?", (r,)),
        }

    @app.get("/api/skills")
    def skills(rid: int | None = None, ticker: str | None = None) -> dict[str, Any]:
        r = run_id(rid)
        sql = "SELECT ticker, skill, grp, value, score, explanation FROM skill_outputs WHERE run_id=?"
        args: tuple[Any, ...] = (r,)
        if ticker:
            sql += " AND ticker=?"
            args += (ticker,)
        return {"run_id": r, "outputs": journal.query(sql, args)}

    @app.get("/api/library")
    def library() -> list[dict[str, Any]]:
        return [{"name": s.name, "group": s.group, "summary": s.summary, "needs": list(s.needs)} for s in list_skills()]

    @app.get("/api/backtests")
    def backtests() -> list[dict[str, Any]]:
        if not bt_dir.exists():
            return []
        return [json.loads(p.read_text()) for p in sorted(bt_dir.glob("*.json"))]

    return app
