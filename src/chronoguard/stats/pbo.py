"""Probability of Backtest Overfitting (PBO) via CSCV."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PBOResult:
    """Result of a CSCV Probability of Backtest Overfitting calculation."""

    pbo: float
    n_combinations: int
    n_partitions: int
    median_logit: float
    logits: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "pbo": self.pbo,
            "n_combinations": self.n_combinations,
            "n_partitions": self.n_partitions,
            "median_logit": self.median_logit,
        }


def _sharpe_columns(matrix: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, Any]:
    means = np.mean(matrix, axis=0)
    stds = np.std(matrix, axis=0, ddof=1)
    safe_stds = np.where(stds == 0.0, np.nan, stds)
    sr = means / safe_stds
    return np.asarray(np.where(np.isfinite(sr), sr, -np.inf), dtype=np.float64)


def probability_of_backtest_overfitting(
    returns_matrix: ArrayLike,
    *,
    n_partitions: int = 8,
) -> PBOResult:
    """Estimate PBO using Combinatorially Symmetric Cross-Validation (CSCV).

    Parameters
    ----------
    returns_matrix:
        2D array of shape ``(n_obs, n_strategies)``.
    n_partitions:
        Even number of chronological blocks ``S`` (default ``8`` -> 70 splits).
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"returns_matrix must be 2D (n_obs, n_strategies), got ndim={mat.ndim}.")
    n_obs, n_strat = mat.shape
    if n_strat < 2:
        raise ValueError(f"Need at least 2 strategies/trials for PBO, got {n_strat}.")
    if n_partitions < 4 or n_partitions % 2 != 0:
        raise ValueError(f"n_partitions must be an even integer >= 4, got {n_partitions}.")
    if n_obs < n_partitions * 2:
        raise ValueError(
            f"Need at least {n_partitions * 2} observations for {n_partitions} partitions, "
            f"got {n_obs}."
        )
    if not np.all(np.isfinite(mat)):
        raise ValueError("returns_matrix must contain only finite values.")

    n_comb = math.comb(n_partitions, n_partitions // 2)
    if n_comb > 20_000:
        raise ValueError(
            f"n_partitions={n_partitions} produces {n_comb} combinations (>20,000 limit)."
        )

    blocks = np.array_split(mat, n_partitions, axis=0)
    half = n_partitions // 2
    all_indices = set(range(n_partitions))
    logits: list[float] = []

    for is_idx in itertools.combinations(range(n_partitions), half):
        oos_idx = sorted(all_indices.difference(is_idx))
        is_mat = np.vstack([blocks[i] for i in is_idx])
        oos_mat = np.vstack([blocks[i] for i in oos_idx])

        is_sr = _sharpe_columns(is_mat)
        oos_sr = _sharpe_columns(oos_mat)
        best_is = int(np.argmax(is_sr))

        # Relative rank in (0, 1) using average-safe strict/equal positioning.
        rank = float(np.sum(oos_sr <= oos_sr[best_is]))
        omega = min(max(rank / (n_strat + 1.0), 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))

    logit_arr = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(logit_arr <= 0.0))
    return PBOResult(
        pbo=pbo,
        n_combinations=len(logits),
        n_partitions=n_partitions,
        median_logit=float(np.median(logit_arr)),
        logits=tuple(logits),
    )
