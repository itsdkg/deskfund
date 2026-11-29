"""Portfolio construction skills.

Cross-sectional skills read ``data.panel`` (daily closes, one column per
ticker) and return weights in ``detail``. ``kelly_capped`` sizes a single
holding from its own return history.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .base import TRADING_DAYS, MarketData, SkillResult, missing, skill

P = ("panel",)


def _panel_returns(data: MarketData, window: int) -> pd.DataFrame:
    if data.panel is None or data.panel.empty:
        raise ValueError("no panel")
    r = data.panel.pct_change().iloc[-window:].dropna(axis=1, thresh=int(window * 0.8)).dropna()
    if r.shape[0] < 40 or r.shape[1] < 1:
        raise ValueError("panel too short")
    return r


def shrunk_cov(r: pd.DataFrame, shrink: float = 0.3) -> np.ndarray:
    """Sample covariance shrunk toward its diagonal (simple, stable for small samples)."""
    s = r.cov().to_numpy()
    return (1 - shrink) * s + shrink * np.diag(np.diag(s))


def _port_vol(w: np.ndarray, cov: np.ndarray) -> float:
    return float(math.sqrt(max(w @ cov @ w, 0.0) * TRADING_DAYS))


def _result(name: str, cols: list[str], w: np.ndarray, cov: np.ndarray, label: str) -> SkillResult:
    w = np.clip(w, 0, None)
    w = w / w.sum()
    vol = _port_vol(w, cov)
    top = sorted(zip(cols, w, strict=True), key=lambda x: -x[1])[:3]
    tops = ", ".join(f"{t} {x:.0%}" for t, x in top)
    return SkillResult(
        name, vol, f"{label}: est. vol {vol:.1%}; top {tops}", detail=dict(zip(cols, map(float, w), strict=True))
    )


@skill("portfolio", needs=P)
def equal_weight(data: MarketData, window: int = 252) -> SkillResult:
    """1/N weights across the panel; the naive diversification benchmark."""
    r = _panel_returns(data, window)
    w = np.full(r.shape[1], 1 / r.shape[1])
    return _result("equal_weight", list(r.columns), w, shrunk_cov(r), "equal weight")


@skill("portfolio", needs=P)
def inverse_volatility(data: MarketData, window: int = 126) -> SkillResult:
    """Weights proportional to 1 / volatility, so calmer assets get more capital."""
    r = _panel_returns(data, window)
    vol = r.std().to_numpy()
    w = 1 / np.where(vol > 0, vol, np.nan)
    w = np.nan_to_num(w)
    return _result("inverse_volatility", list(r.columns), w, shrunk_cov(r), "inverse vol")


def erc_weights(cov: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Equal risk contribution weights via a damped multiplicative fixed point."""
    n = cov.shape[0]
    w = np.full(n, 1 / n)
    for _ in range(iters):
        mrc = cov @ w
        rc = w * mrc
        target = rc.sum() / n
        new = w * np.sqrt(target / np.maximum(rc, 1e-18))
        new /= new.sum()
        if np.abs(new - w).max() < tol:
            w = new
            break
        w = new
    return w


@skill("portfolio", needs=P)
def risk_parity(data: MarketData, window: int = 252) -> SkillResult:
    """Equal risk contribution: each asset adds the same share of portfolio variance.

    Unlike inverse volatility this accounts for correlations.
    """
    r = _panel_returns(data, window)
    cov = shrunk_cov(r)
    return _result("risk_parity", list(r.columns), erc_weights(cov), cov, "risk parity")


@skill("portfolio", needs=P)
def min_variance(data: MarketData, window: int = 252, iters: int = 2000) -> SkillResult:
    """Long-only minimum-variance weights (projected gradient on a shrunk covariance)."""
    r = _panel_returns(data, window)
    cov = shrunk_cov(r)
    n = cov.shape[0]
    w = np.full(n, 1 / n)
    step = 0.5 / (np.linalg.eigvalsh(cov).max() + 1e-12)
    for _ in range(iters):
        w = _project_simplex(w - step * (cov @ w))
    return _result("min_variance", list(r.columns), w, cov, "min variance")


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum w = 1}."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[k] - 1) / (k + 1)
    return np.maximum(v - theta, 0)


@skill("portfolio")
def kelly_capped(data: MarketData, window: int = 252, fraction: float = 0.5, cap: float = 0.25) -> SkillResult:
    """Fractional Kelly position size mu / sigma^2, scaled by ``fraction`` and capped.

    Full Kelly is far too aggressive on noisy estimates, so half Kelly with a
    hard cap per name is used. Negative edges size to zero.
    """
    n = "kelly_capped"
    r = data.returns.iloc[-window:]
    if len(r) < 60:
        return missing(n, "60 days of returns")
    mu, var = r.mean() * TRADING_DAYS, r.var() * TRADING_DAYS
    raw = float(mu / var) if var else 0.0
    size = float(min(max(raw * fraction, 0.0), cap))
    return SkillResult(
        n,
        size,
        f"Kelly {raw:.2f}, sized {size:.0%} after {fraction:.0%} scaling and {cap:.0%} cap",
        detail={"raw_kelly": raw},
    )


@skill("portfolio", needs=P)
def correlation_clustering(data: MarketData, window: int = 252, threshold: float = 0.7) -> SkillResult:
    """Average-linkage clustering of return correlations; merges while avg corr > threshold.

    Value is the number of clusters (effective independent bets); detail maps
    ticker to cluster id.
    """
    r = _panel_returns(data, window)
    corr = r.corr().to_numpy()
    clusters: list[list[int]] = [[i] for i in range(corr.shape[0])]
    while len(clusters) > 1:
        best, pair = -2.0, (0, 0)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                c = corr[np.ix_(clusters[a], clusters[b])].mean()
                if c > best:
                    best, pair = c, (a, b)
        if best < threshold:
            break
        a, b = pair
        clusters[a] += clusters.pop(b)
    cols = list(r.columns)
    detail = {cols[i]: float(k) for k, members in enumerate(clusters) for i in members}
    groups = "; ".join("+".join(cols[i] for i in m) for m in clusters if len(m) > 1)
    return SkillResult(
        "correlation_clustering",
        float(len(clusters)),
        f"{len(clusters)} clusters from {len(cols)} assets" + (f" (grouped: {groups})" if groups else ""),
        detail=detail,
    )


@skill("portfolio", needs=P)
def diversification_ratio(data: MarketData, window: int = 252) -> SkillResult:
    """Weighted average asset vol over portfolio vol for equal weights (1 = no diversification)."""
    r = _panel_returns(data, window)
    cov = shrunk_cov(r, shrink=0.0)
    w = np.full(r.shape[1], 1 / r.shape[1])
    vols = np.sqrt(np.diag(cov))
    pv = math.sqrt(w @ cov @ w)
    v = float(w @ vols / pv) if pv else 1.0
    return SkillResult("diversification_ratio", v, f"diversification ratio {v:.2f} (equal weight)")
