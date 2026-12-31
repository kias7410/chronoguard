"""Unit tests for Pillar 2 (PIT and revision snapshot auditing)."""

from __future__ import annotations

import pandas as pd
import pytest

from chronoguard import assert_pit_valid, audit_pit, audit_revisions, reconstruct_as_of


def test_audit_pit_normalizes_different_timezones_to_utc() -> None:
    df = pd.DataFrame(
        {
            # 09:00 JST == 00:00 UTC (exact equality -> valid)
            "available_at": pd.to_datetime(["2025-01-01T09:00:00+09:00"]),
            "decision_at": pd.to_datetime(["2025-01-01T00:00:00+00:00"]),
        }
    )
    result = assert_pit_valid(df)
    assert result.passed


def test_audit_pit_naive_warn_policy_allows_with_warning() -> None:
    df = pd.DataFrame(
        {
            "available_at": pd.to_datetime(["2025-01-01"]),
            "decision_at": pd.to_datetime(["2025-01-02"]),
        }
    )
    failed = audit_pit(df, naive_policy="fail")
    assert failed.status == "failed"
    assert failed.findings[0].code == "pit_naive_datetime"

    warned = audit_pit(df, naive_policy="warn")
    assert warned.status == "passed"
    assert "warnings" in warned.metadata


def test_audit_pit_empty_and_missing_columns() -> None:
    empty = audit_pit(pd.DataFrame())
    assert empty.status == "skipped"

    missing = audit_pit(pd.DataFrame({"other": [1]}))
    assert missing.status == "failed"
    assert missing.findings[0].code == "pit_missing_columns"


def test_reconstruct_as_of_is_deterministic_with_sha256() -> None:
    revisions = pd.DataFrame(
        {
            "entity_id": ["B", "A", "A"],
            "period": ["2024Q4", "2024Q4", "2024Q4"],
            "revision_id": [1, 1, 2],
            "available_at": pd.to_datetime(
                ["2025-01-05T00:00Z", "2025-01-03T00:00Z", "2025-01-20T00:00Z"], utc=True
            ),
            "value": [20.0, 10.0, 12.0],
        }
    )
    snap1, hash1 = reconstruct_as_of(revisions, as_of="2025-01-10T00:00Z")
    snap2, hash2 = reconstruct_as_of(revisions.iloc[::-1], as_of="2025-01-10T00:00Z")
    assert hash1 == hash2
    assert len(hash1) == 64
    assert len(snap1) == 2
    assert snap1.loc[snap1["entity_id"] == "A", "value"].item() == 10.0
    assert snap2.equals(snap1)

    res = audit_revisions(revisions, as_of="2025-01-10T00:00Z", snapshot_df=snap1)
    assert res.passed
    assert res.metadata["expected_sha256"] == hash1


def test_assert_pit_valid_raises_on_future_available() -> None:
    df = pd.DataFrame(
        {
            "available_at": pd.to_datetime(["2025-01-10T00:00Z"], utc=True),
            "decision_at": pd.to_datetime(["2025-01-01T00:00Z"], utc=True),
        }
    )
    with pytest.raises(AssertionError, match="pit_future_available"):
        assert_pit_valid(df)
