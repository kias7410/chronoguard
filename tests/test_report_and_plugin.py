"""Unit tests for report rendering and pytest plugin integration."""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from chronoguard import (
    AuditResult,
    audit_causal,
    render_summary_table,
    results_to_json,
    to_markdown,
)


@pytest.mark.chronoguard
def test_report_markdown_and_json_renderers() -> None:
    df = pd.DataFrame({"a": np.arange(20, dtype=np.float64)})
    res = audit_causal(lambda d: d.shift(-1), df, cutoffs=(10,), name="demo_leak")

    md = to_markdown(res)
    assert "### [FAIL] `demo_leak`" in md
    assert "`future_perturbation_leak`" in md
    assert "max_lag=1" in md

    table = render_summary_table([res])
    assert "| Audit | Status | Findings | Summary |" in table
    assert "`demo_leak`" in table

    payload = json.loads(results_to_json([res]))
    assert isinstance(payload, list)
    assert payload[0]["name"] == "demo_leak"


@pytest.mark.chronoguard
def test_pytest_plugin_fixtures(
    causal_auditor: Callable[..., AuditResult],
    pit_auditor: Callable[..., AuditResult],
    cv_auditor: Callable[..., AuditResult],
    chronoguard_report_sink: list[AuditResult],
) -> None:
    df = pd.DataFrame({"a": np.arange(30, dtype=np.float64)})
    chronoguard_report_sink.append(causal_auditor(lambda d: d.shift(1), df))

    pit_df = pd.DataFrame(
        {
            "available_at": pd.to_datetime(["2025-01-01T00:00Z"], utc=True),
            "decision_at": pd.to_datetime(["2025-01-02T00:00Z"], utc=True),
        }
    )
    chronoguard_report_sink.append(pit_auditor(pit_df))
    chronoguard_report_sink.append(cv_auditor([(list(range(0, 10)), list(range(10, 20)))]))

    assert all(r.passed for r in chronoguard_report_sink)
