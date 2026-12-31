"""Unit tests for Pillar 4 optional statistical overfitting audit module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chronoguard.stats import (
    audit_trials,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
)


def test_dsr_decreases_with_more_trials() -> None:
    rng = np.random.default_rng(10)
    returns = rng.normal(loc=0.002, scale=0.01, size=250)

    few = deflated_sharpe_ratio(returns, n_trials=1)
    many = deflated_sharpe_ratio(returns, n_trials=100)

    assert 0.0 <= many.dsr <= few.dsr <= 1.0
    assert many.expected_max_sr > few.expected_max_sr


def test_dsr_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="n_trials"):
        deflated_sharpe_ratio([0.01, 0.02, 0.03], n_trials=0)
    with pytest.raises(ValueError, match="finite"):
        deflated_sharpe_ratio([0.01, np.nan, 0.03], n_trials=2)
    with pytest.raises(ValueError, match="zero"):
        deflated_sharpe_ratio([0.01, 0.01, 0.01], n_trials=2)


def test_pbo_distinguishes_noise_from_dominant_signal() -> None:
    rng = np.random.default_rng(21)
    # Pure noise matrix: best IS strategy tends to disappoint OOS.
    noise_mat = rng.normal(loc=0.0, scale=0.01, size=(160, 8))
    noise_pbo = probability_of_backtest_overfitting(noise_mat, n_partitions=8)
    assert noise_pbo.n_combinations == 70
    assert 0.0 <= noise_pbo.pbo <= 1.0

    # One clearly superior strategy should consistently win both IS and OOS.
    signal_mat = rng.normal(loc=0.0, scale=0.01, size=(160, 8))
    signal_mat[:, 0] += 0.015
    signal_pbo = probability_of_backtest_overfitting(signal_mat, n_partitions=8)
    assert signal_pbo.pbo < 0.1


def test_audit_trials_csv_and_jsonl(tmp_path: Path) -> None:
    ledger_df = pd.DataFrame(
        {
            "trial_id": [f"t{i}" for i in range(5)],
            "gross_return": [0.0010, 0.0008, 0.0009, 0.0007, 0.0006],
            "cost": [0.0006, 0.0006, 0.0006, 0.0006, 0.0006],
        }
    )
    csv_path = tmp_path / "trials.csv"
    jsonl_path = tmp_path / "trials.jsonl"
    ledger_df.to_csv(csv_path, index=False)
    ledger_df.to_json(jsonl_path, orient="records", lines=True)

    # 2x cost (0.0012) exceeds gross return (0.0008 avg) -> cost_sensitivity_fail.
    csv_res = audit_trials(csv_path, cost_multipliers=(1.0, 2.0))
    assert csv_res.status == "failed"
    assert any(f.code == "cost_sensitivity_fail" for f in csv_res.findings)

    jsonl_res = audit_trials(jsonl_path, cost_multipliers=(1.0,))
    assert jsonl_res.passed
    assert jsonl_res.metadata["n_trials"] == 5


def test_audit_trials_empty_ledger_skips() -> None:
    res = audit_trials(pd.DataFrame())
    assert res.status == "skipped"
    assert res.findings[0].code == "empty_ledger"


def test_audit_trials_skips_when_no_gates_evaluated() -> None:
    ledger = pd.DataFrame({"trial_id": ["t1", "t2", "t3"], "note": ["a", "b", "c"]})
    res = audit_trials(ledger)
    assert res.status == "skipped"
    assert res.findings[0].code == "no_evaluatable_gates"
    assert res.metadata["evaluated_gates"] == []
