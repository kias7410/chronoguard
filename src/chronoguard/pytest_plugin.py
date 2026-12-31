"""pytest plugin providing chronoguard marker and convenience fixtures."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from chronoguard.causal import assert_causal
from chronoguard.cv import assert_splits_purged
from chronoguard.pit import assert_pit_valid
from chronoguard.types import AuditResult


def pytest_configure(config: pytest.Config) -> None:
    """Register the chronoguard marker."""
    config.addinivalue_line(
        "markers",
        "chronoguard: mark test as a chronoguard time-series leakage or overfitting audit.",
    )


@pytest.fixture
def causal_auditor() -> Callable[..., AuditResult]:
    """Return the assert_causal helper for concise leakage assertions in tests."""
    return assert_causal


@pytest.fixture
def pit_auditor() -> Callable[..., AuditResult]:
    """Return the assert_pit_valid helper for Point-in-Time contract checks."""
    return assert_pit_valid


@pytest.fixture
def cv_auditor() -> Callable[..., AuditResult]:
    """Return the assert_splits_purged helper for CV split auditing."""
    return assert_splits_purged


@pytest.fixture
def chronoguard_report_sink() -> list[AuditResult]:
    """Collect AuditResult objects inside a test for summary/JSON reporting."""
    collected: list[AuditResult] = []
    return collected
