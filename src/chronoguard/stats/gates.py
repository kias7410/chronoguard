"""Experiment ledger and cost-sensitivity statistical audit gates."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from chronoguard.stats.dsr import deflated_sharpe_ratio
from chronoguard.stats.pbo import probability_of_backtest_overfitting
from chronoguard.types import AuditResult, Finding


def _load_ledger(ledger: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(ledger, pd.DataFrame):
        return ledger.copy(deep=True)
    path = Path(ledger)
    if not path.exists():
        raise FileNotFoundError(f"Trial ledger not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported ledger format {suffix!r}; expected .csv or .jsonl.")


def audit_trials(
    ledger: str | Path | pd.DataFrame,
    *,
    selected_returns: ArrayLike | None = None,
    returns_matrix: ArrayLike | None = None,
    gross_return_col: str = "gross_return",
    cost_col: str = "cost",
    trial_id_col: str = "trial_id",
    cost_multipliers: Sequence[float] = (1.0, 2.0),
    min_dsr: float = 0.95,
    max_pbo: float = 0.50,
    n_trials: int | None = None,
    n_partitions: int = 8,
    name: str = "statistical_audit",
) -> AuditResult:
    """Audit an experiment trial ledger (including failed trials) for overfitting gates."""
    df = _load_ledger(ledger)
    if df.empty:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(Finding(code="empty_ledger", message="Trial ledger is empty."),),
            summary="Skipped: trial ledger is empty.",
            metadata={"n_rows": 0},
        )

    effective_trials = (
        int(n_trials)
        if n_trials is not None
        else int(df[trial_id_col].nunique()) if trial_id_col in df.columns else len(df)
    )
    findings: list[Finding] = []
    evaluated_gates: list[str] = []
    metadata: dict[str, Any] = {
        "n_rows": len(df),
        "n_trials": effective_trials,
        "min_dsr": min_dsr,
        "max_pbo": max_pbo,
    }

    # 1. Cost-multiplier sensitivity gate (if gross return and cost columns exist).
    if gross_return_col in df.columns and cost_col in df.columns:
        evaluated_gates.append("cost_sensitivity")
        gross = df[gross_return_col].to_numpy(dtype=np.float64)
        cost = df[cost_col].to_numpy(dtype=np.float64)
        cost_results: dict[str, float] = {}
        for mult in cost_multipliers:
            adj = gross - float(mult) * cost
            mean_adj = float(np.mean(adj))
            cost_results[f"{mult:g}x"] = mean_adj
            if mean_adj <= 0.0:
                findings.append(
                    Finding(
                        code="cost_sensitivity_fail",
                        message=(
                            f"Mean net return drops to {mean_adj:.6g} under "
                            f"{mult:g}x cost multiplier."
                        ),
                        details={"cost_multiplier": float(mult), "mean_net_return": mean_adj},
                    )
                )
        metadata["cost_sensitivity_mean_return"] = cost_results

    # 2. Deflated Sharpe Ratio gate.
    if selected_returns is not None:
        evaluated_gates.append("dsr")
        dsr_res = deflated_sharpe_ratio(selected_returns, n_trials=effective_trials)
        metadata["dsr"] = dsr_res.to_dict()
        if dsr_res.dsr < min_dsr:
            findings.append(
                Finding(
                    code="dsr_below_threshold",
                    message=(
                        f"DSR {dsr_res.dsr:.4f} is below minimum threshold {min_dsr:.4f} "
                        f"(n_trials={effective_trials})."
                    ),
                    details=dsr_res.to_dict(),
                )
            )

    # 3. Probability of Backtest Overfitting (CSCV) gate.
    if returns_matrix is not None:
        evaluated_gates.append("pbo")
        pbo_res = probability_of_backtest_overfitting(
            returns_matrix, n_partitions=n_partitions
        )
        metadata["pbo"] = pbo_res.to_dict()
        if pbo_res.pbo > max_pbo:
            findings.append(
                Finding(
                    code="pbo_above_threshold",
                    message=(
                        f"PBO {pbo_res.pbo:.4f} exceeds maximum threshold {max_pbo:.4f} "
                        f"(n_combinations={pbo_res.n_combinations})."
                    ),
                    details=pbo_res.to_dict(),
                )
            )

    metadata["evaluated_gates"] = evaluated_gates

    if not evaluated_gates:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(
                Finding(
                    code="no_evaluatable_gates",
                    message=(
                        f"No statistical gates were evaluated: ledger lacks "
                        f"({gross_return_col!r}, {cost_col!r}) columns and neither "
                        f"selected_returns nor returns_matrix was provided."
                    ),
                ),
            ),
            summary="Skipped: no statistical gates could be evaluated from the provided inputs.",
            metadata=metadata,
        )

    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=f"Detected {len(findings)} statistical overfitting/cost gate violation(s).",
            metadata=metadata,
        )

    return AuditResult(
        name=name,
        status="passed",
        findings=(),
        summary=f"Passed statistical audit gates (n_trials={effective_trials}).",
        metadata=metadata,
    )
