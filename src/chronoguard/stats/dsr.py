"""Deflated Sharpe Ratio (DSR) following Bailey & Lopez de Prado (2014)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class DSRResult:
    """Result of a Deflated Sharpe Ratio calculation."""

    dsr: float
    observed_sr: float
    expected_max_sr: float
    skewness: float
    kurtosis: float
    n_obs: int
    n_trials: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "dsr": self.dsr,
            "observed_sr": self.observed_sr,
            "expected_max_sr": self.expected_max_sr,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "n_obs": self.n_obs,
            "n_trials": self.n_trials,
        }


def deflated_sharpe_ratio(
    returns: ArrayLike,
    *,
    n_trials: int,
    sr_benchmark: float = 0.0,
    sr_trials_std: float | None = None,
) -> DSRResult:
    """Compute the Deflated Sharpe Ratio (probability observed SR exceeds null max SR).

    Requires the optional ``scipy`` dependency (``pip install chronoguard[stats]``).
    """
    from scipy.stats import norm

    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")

    arr = np.asarray(returns, dtype=np.float64).ravel()
    if arr.size < 3:
        raise ValueError(f"Need at least 3 return observations for DSR, got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must contain only finite values (no NaN or inf).")

    n_obs = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std == 0.0:
        raise ValueError("returns standard deviation is zero; Sharpe ratio is undefined.")

    sr_hat = mean / std
    centered = (arr - mean) / std
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))  # Pearson kurtosis (normal == 3.0)

    if n_trials == 1:
        expected_max_sr = float(sr_benchmark)
    else:
        trial_std = float(sr_trials_std) if sr_trials_std is not None else 1.0 / math.sqrt(n_obs)
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        expected_max_sr = float(sr_benchmark) + trial_std * (
            (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
        )

    denom_sq = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat**2)
    if denom_sq <= 0.0:
        raise ValueError(
            f"Non-positive Sharpe ratio variance denominator ({denom_sq:.6g}); "
            "check skewness/kurtosis of returns."
        )

    z_score = ((sr_hat - expected_max_sr) * math.sqrt(n_obs - 1.0)) / math.sqrt(denom_sq)
    dsr = float(norm.cdf(z_score))

    return DSRResult(
        dsr=dsr,
        observed_sr=sr_hat,
        expected_max_sr=expected_max_sr,
        skewness=skew,
        kurtosis=kurt,
        n_obs=n_obs,
        n_trials=int(n_trials),
    )
