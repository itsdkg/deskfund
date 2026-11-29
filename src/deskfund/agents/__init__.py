"""The four desks: research, analyst, risk and portfolio manager."""

from .analyst import AnalystAgent, Thesis
from .manager import PMConfig, PortfolioManager, Proposal
from .research import Dossier, ResearchAgent, slice_as_of
from .risk import RiskAgent, RiskLimits, RiskReview

__all__ = [
    "AnalystAgent",
    "Dossier",
    "PMConfig",
    "PortfolioManager",
    "Proposal",
    "ResearchAgent",
    "RiskAgent",
    "RiskLimits",
    "RiskReview",
    "Thesis",
    "slice_as_of",
]
