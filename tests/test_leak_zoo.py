"""Leak Zoo self-verification tests: guarantee FN=0 and FP=0 on known specimens."""

from __future__ import annotations

import importlib.util

import pytest

from chronoguard.causal import audit_causal
from chronoguard.leak_zoo import (
    AuditSpecimen,
    CausalSpecimen,
    get_causal_specimens,
    get_cv_specimens,
    get_pit_specimens,
)

_HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


@pytest.mark.parametrize(
    "specimen",
    get_causal_specimens(include_sklearn=True),
    ids=lambda s: s.name,
)
def test_leak_zoo_causal_specimen(specimen: CausalSpecimen) -> None:
    if specimen.requires_sklearn and not _HAS_SKLEARN:
        pytest.skip("scikit-learn optional dependency is not installed.")

    df = specimen.make_input()
    result = audit_causal(
        specimen.fn,
        df,
        cutoffs=specimen.cutoffs,
        name=specimen.name,
    )
    assert result.status == specimen.expected_status, result.format_report()

    if specimen.expected_status == "failed":
        pert_findings = [f for f in result.findings if f.mode == "perturbation"]
        assert pert_findings, f"Expected perturbation finding for {specimen.name}"
        attr = pert_findings[0].attribution
        assert attr is not None

        if specimen.expected_culprit_columns is not None:
            assert attr.culprit_columns == specimen.expected_culprit_columns

        if specimen.expected_max_leak_lag is not None:
            assert attr.max_leak_lag == specimen.expected_max_leak_lag


@pytest.mark.parametrize(
    "specimen",
    [*get_pit_specimens(), *get_cv_specimens()],
    ids=lambda s: s.name,
)
def test_leak_zoo_pit_and_cv_specimen(specimen: AuditSpecimen) -> None:
    result = specimen.run()
    assert result.status == specimen.expected_status, result.format_report()
    if specimen.expected_code is not None:
        assert any(
            f.code == specimen.expected_code for f in result.findings
        ), result.format_report()
