"""SQLite journal: every run, skill output, thesis, decision and paper trade."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, as_of TEXT NOT NULL, kind TEXT NOT NULL,
    tickers TEXT NOT NULL, config TEXT NOT NULL, narrator TEXT
);
CREATE TABLE IF NOT EXISTS skill_outputs (
    run_id INTEGER, ticker TEXT, skill TEXT, grp TEXT,
    value REAL, score REAL, explanation TEXT
);
CREATE TABLE IF NOT EXISTS theses (
    run_id INTEGER, ticker TEXT, score REAL, stance TEXT, text TEXT, narrative TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    run_id INTEGER, agent TEXT, ticker TEXT, action TEXT, weight REAL, reasoning TEXT
);
CREATE TABLE IF NOT EXISTS trades (
    run_id INTEGER, as_of TEXT, ticker TEXT, side TEXT,
    shares REAL, price REAL, notional REAL, cost REAL
);
CREATE TABLE IF NOT EXISTS positions (ticker TEXT PRIMARY KEY, shares REAL NOT NULL);
CREATE TABLE IF NOT EXISTS account (key TEXT PRIMARY KEY, value REAL NOT NULL);
CREATE TABLE IF NOT EXISTS equity (as_of TEXT, run_id INTEGER, equity REAL, cash REAL);
CREATE INDEX IF NOT EXISTS ix_skill_run ON skill_outputs(run_id);
CREATE INDEX IF NOT EXISTS ix_dec_run ON decisions(run_id);
"""


class Journal:
    def __init__(self, path: str | Path = "data/journal.sqlite") -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ----------------------------------------------------------------- writes
    def start_run(self, as_of: str, kind: str, tickers: list[str], config: dict[str, Any], narrator: str | None) -> int:
        cur = self.db.execute(
            "INSERT INTO runs (ts, as_of, kind, tickers, config, narrator) VALUES (?,?,?,?,?,?)",
            (
                datetime.now(UTC).isoformat(timespec="seconds"),
                as_of,
                kind,
                ",".join(tickers),
                json.dumps(config, default=str),
                narrator,
            ),
        )
        self.db.commit()
        return int(cur.lastrowid or 0)

    def log_skills(self, run_id: int, rows: Iterable[tuple[str, str, str, float | None, float | None, str]]) -> None:
        self.db.executemany("INSERT INTO skill_outputs VALUES (?,?,?,?,?,?,?)", [(run_id, *r) for r in rows])
        self.db.commit()

    def log_thesis(self, run_id: int, ticker: str, score: float, stance: str, text: str, narrative: str | None) -> None:
        self.db.execute("INSERT INTO theses VALUES (?,?,?,?,?,?)", (run_id, ticker, score, stance, text, narrative))
        self.db.commit()

    def log_decision(
        self, run_id: int, agent: str, ticker: str, action: str, weight: float | None, reasoning: str
    ) -> None:
        self.db.execute(
            "INSERT INTO decisions VALUES (?,?,?,?,?,?)", (run_id, agent, ticker, action, weight, reasoning)
        )
        self.db.commit()

    def log_trade(
        self, run_id: int, as_of: str, ticker: str, side: str, shares: float, price: float, cost: float
    ) -> None:
        self.db.execute(
            "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?)",
            (run_id, as_of, ticker, side, shares, price, shares * price, cost),
        )
        self.db.commit()

    def log_equity(self, as_of: str, run_id: int, equity: float, cash: float) -> None:
        self.db.execute("INSERT INTO equity VALUES (?,?,?,?)", (as_of, run_id, equity, cash))
        self.db.commit()

    # ------------------------------------------------------------ paper book
    def get_account(self, key: str, default: float | None = None) -> float | None:
        row = self.db.execute("SELECT value FROM account WHERE key=?", (key,)).fetchone()
        return float(row[0]) if row else default

    def set_account(self, key: str, value: float) -> None:
        self.db.execute("INSERT OR REPLACE INTO account VALUES (?,?)", (key, value))
        self.db.commit()

    def positions(self) -> dict[str, float]:
        return {r["ticker"]: r["shares"] for r in self.db.execute("SELECT * FROM positions WHERE shares != 0")}

    def set_positions(self, pos: dict[str, float]) -> None:
        self.db.execute("DELETE FROM positions")
        self.db.executemany("INSERT INTO positions VALUES (?,?)", [(k, v) for k, v in pos.items() if abs(v) > 1e-9])
        self.db.commit()

    # ------------------------------------------------------------------ reads
    def query(self, sql: str, args: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.execute(sql, args)]

    def latest_run_id(self, kind: str = "run") -> int | None:
        row = self.db.execute("SELECT MAX(id) FROM runs WHERE kind=?", (kind,)).fetchone()
        return row[0] if row and row[0] is not None else None
