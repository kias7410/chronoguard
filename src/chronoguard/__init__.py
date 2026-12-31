"""chronoguard: Generic time-series leakage and overfitting audit framework."""

from chronoguard.causal import (
    DEFAULT_PERTURBATIONS,
    FINITE_PERTURBATIONS,
    assert_causal,
    audit_causal,
)
from chronoguard.cv import assert_splits_purged, audit_pipeline_fit, audit_splits
from chronoguard.pit import assert_pit_valid, audit_pit, audit_revisions, reconstruct_as_of
from chronoguard.report import render_summary_table, results_to_json, to_json, to_markdown
from chronoguard.types import Attribution, AuditResult, AuditStatus, Finding

__all__ = [
    "DEFAULT_PERTURBATIONS",
    "FINITE_PERTURBATIONS",
    "Attribution",
    "AuditResult",
    "AuditStatus",
    "Finding",
    "assert_causal",
    "assert_pit_valid",
    "assert_splits_purged",
    "audit_causal",
    "audit_pipeline_fit",
    "audit_pit",
    "audit_revisions",
    "audit_splits",
    "reconstruct_as_of",
    "render_summary_table",
    "results_to_json",
    "to_json",
    "to_markdown",
]
__version__ = "0.1.0"
