"""Unit tests for Pillar 3 (Purged/Embargoed CV and pipeline fit auditing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from chronoguard import assert_splits_purged, audit_pipeline_fit, audit_splits


def test_audit_splits_accepts_sklearn_timeseries_split() -> None:
    splitter = TimeSeriesSplit(n_splits=3)
    res = assert_splits_purged(splitter, n_samples=40)
    assert res.passed
    assert res.metadata["n_folds"] == 3


def test_audit_splits_detects_t1_datetime_purge_leak() -> None:
    idx = pd.date_range("2025-01-01", periods=20, freq="D", tz="UTC")
    t1 = idx + pd.Timedelta(days=5)
    splits = [(list(range(0, 10)), list(range(12, 18)))]

    res = audit_splits(splits, timestamps=idx, t1=t1)
    assert res.status == "failed"
    assert any(f.code == "cv_purge_leak" for f in res.findings)


def test_audit_splits_passes_with_sufficient_gap() -> None:
    idx = pd.date_range("2025-01-01", periods=30, freq="D", tz="UTC")
    t1 = idx + pd.Timedelta(days=2)
    splits = [(list(range(0, 10)), list(range(15, 22)))]

    res = assert_splits_purged(splits, timestamps=idx, t1=t1)
    assert res.passed


def test_audit_splits_accepts_timedelta_horizon_and_embargo_on_tz_index() -> None:
    idx = pd.date_range("2025-01-01", periods=30, freq="D", tz="UTC")
    splits = [(list(range(0, 10)), list(range(16, 22)))]

    res = assert_splits_purged(
        splits,
        timestamps=idx,
        horizon=pd.Timedelta(days=5),
        embargo=pd.Timedelta(days=2),
    )
    assert res.passed


def test_audit_splits_raises_on_empty_iterator() -> None:
    res = audit_splits([])
    assert res.status == "skipped"


def test_audit_splits_raises_assertion_on_overlap() -> None:
    with pytest.raises(AssertionError, match="cv_overlap"):
        assert_splits_purged([(list(range(0, 10)), list(range(9, 15)))])


def test_audit_pipeline_fit_detects_standard_scaler_sensitivity() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(loc=0.0, scale=1.0, size=(50, 2))
    # Shift validation regime so full-fit vs train-only fit clearly diverges.
    x[25:] += 10.0

    res = audit_pipeline_fit(StandardScaler(), x)
    assert res.status == "failed"
    assert res.findings[0].code == "fit_before_split_sensitivity"
