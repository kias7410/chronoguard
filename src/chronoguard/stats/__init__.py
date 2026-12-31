"""Pillar 4: Optional statistical overfitting audit module (requires scipy)."""

from chronoguard.stats.dsr import DSRResult, deflated_sharpe_ratio
from chronoguard.stats.gates import audit_trials
from chronoguard.stats.pbo import PBOResult, probability_of_backtest_overfitting

__all__ = [
    "DSRResult",
    "PBOResult",
    "audit_trials",
    "deflated_sharpe_ratio",
    "probability_of_backtest_overfitting",
]
