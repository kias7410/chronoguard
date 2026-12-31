"""Unit tests for the chronoguard CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from chronoguard.cli import main


def test_cli_leak_zoo_passes_with_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["leak-zoo", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert len(payload) == 19
    assert all(item["status"] == "passed" for item in payload)


def test_cli_pit_returns_nonzero_on_violation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_csv = tmp_path / "bad_pit.csv"
    pd.DataFrame(
        {
            "available_at": ["2025-01-10T00:00Z"],
            "decision_at": ["2025-01-01T00:00Z"],
        }
    ).to_csv(bad_csv, index=False)

    rc = main(["pit", str(bad_csv), "--format", "text"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "pit_future_available" in out


def test_cli_stats_cost_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = tmp_path / "ledger.csv"
    pd.DataFrame(
        {
            "trial_id": ["a", "b"],
            "gross_return": [0.001, 0.001],
            "cost": [0.0006, 0.0006],
        }
    ).to_csv(ledger, index=False)

    rc_fail = main(["stats", str(ledger), "--cost-multipliers", "1.0,2.0", "--format", "json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["status"] == "failed"

    rc_pass = main(["stats", str(ledger), "--cost-multipliers", "1.0", "--format", "markdown"])
    assert rc_pass == 0
