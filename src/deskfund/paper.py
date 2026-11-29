"""Paper portfolio: simulated cash and shares stored in the journal.

There is no broker connection anywhere in deskfund. "Trades" are rows in a
local SQLite file, filled at the last close plus a flat cost in basis points.
"""

from __future__ import annotations

from dataclasses import dataclass

from .journal import Journal

INITIAL_CASH = 100_000.0


@dataclass
class Fill:
    ticker: str
    side: str
    shares: float
    price: float
    cost: float


class PaperPortfolio:
    def __init__(self, journal: Journal, initial_cash: float = INITIAL_CASH, cost_bps: float = 5.0) -> None:
        self.j = journal
        self.cost_bps = cost_bps
        if self.j.get_account("cash") is None:
            self.j.set_account("cash", initial_cash)
            self.j.set_account("initial", initial_cash)
            self.j.set_account("peak", initial_cash)

    @property
    def cash(self) -> float:
        return float(self.j.get_account("cash", 0.0) or 0.0)

    @property
    def positions(self) -> dict[str, float]:
        return self.j.positions()

    def equity(self, prices: dict[str, float]) -> float:
        missing = [t for t in self.positions if t not in prices]
        if missing:
            raise KeyError(f"no price for held positions: {missing}")
        return self.cash + sum(s * prices[t] for t, s in self.positions.items())

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        eq = self.equity(prices)
        return {t: s * prices[t] / eq for t, s in self.positions.items()} if eq else {}

    def drawdown(self, prices: dict[str, float]) -> float:
        eq = self.equity(prices)
        peak = max(self.j.get_account("peak", eq) or eq, eq)
        return eq / peak - 1

    def rebalance(self, targets: dict[str, float], prices: dict[str, float], min_trade: float = 50.0) -> list[Fill]:
        """Move the book to ``targets`` (fractions of equity). Sells first, then buys."""
        eq = self.equity(prices)
        pos = dict(self.positions)
        cash = self.cash
        fills: list[Fill] = []
        wanted = {t: targets.get(t, 0.0) * eq / prices[t] for t in set(targets) | set(pos)}
        order = sorted(wanted, key=lambda t: wanted[t] - pos.get(t, 0.0))  # sells first
        for t in order:
            delta = wanted[t] - pos.get(t, 0.0)
            notional = abs(delta) * prices[t]
            if notional < min_trade:
                continue
            cost = notional * self.cost_bps / 1e4
            if delta > 0:
                notional = min(notional, max(cash - cost, 0.0))
                delta = notional / prices[t]
                if notional < min_trade:
                    continue
            cash -= delta * prices[t] + cost
            pos[t] = pos.get(t, 0.0) + delta
            fills.append(Fill(t, "BUY" if delta > 0 else "SELL", abs(delta), prices[t], cost))
        self.j.set_positions(pos)
        self.j.set_account("cash", cash)
        new_eq = self.equity(prices)
        self.j.set_account("peak", max(self.j.get_account("peak", new_eq) or new_eq, new_eq))
        return fills
