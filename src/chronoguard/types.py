"""Core data structures for chronoguard audit results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

AuditStatus = Literal["passed", "failed", "skipped"]


@dataclass(frozen=True)
class Attribution:
    """Root-cause attribution details for a causal leakage finding."""

    culprit_columns: tuple[str | int, ...] = ()
    max_leak_lag: int | None = None
    first_corrupted_row: int | None = None
    corrupted_rows_count: int = 0
    max_abs_diff: float | None = None


@dataclass(frozen=True)
class Finding:
    """Single audit finding describing a detected violation or skip reason."""

    code: str
    message: str
    cutoff: int | None = None
    mode: str | None = None
    perturbation: str | None = None
    attribution: Attribution | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the finding into a JSON-serializable dictionary."""
        data: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.cutoff is not None:
            data["cutoff"] = self.cutoff
        if self.mode is not None:
            data["mode"] = self.mode
        if self.perturbation is not None:
            data["perturbation"] = self.perturbation
        if self.attribution is not None:
            data["attribution"] = {
                "culprit_columns": list(self.attribution.culprit_columns),
                "max_leak_lag": self.attribution.max_leak_lag,
                "first_corrupted_row": self.attribution.first_corrupted_row,
                "corrupted_rows_count": self.attribution.corrupted_rows_count,
                "max_abs_diff": self.attribution.max_abs_diff,
            }
        if self.details:
            data["details"] = self.details
        return data


@dataclass(frozen=True)
class AuditResult:
    """Structured result returned by all chronoguard audit functions."""

    name: str
    status: AuditStatus
    findings: tuple[Finding, ...] = ()
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Return True when the audit passed with no violations."""
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        """Convert the audit result into a JSON-serializable dictionary."""
        return {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "findings": [finding.to_dict() for finding in self.findings],
            "metadata": self.metadata,
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the audit result to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def format_report(self) -> str:
        """Render a concise human-readable text report."""
        lines = [f"[{self.status.upper()}] {self.name}: {self.summary}"]
        for idx, finding in enumerate(self.findings, start=1):
            parts = [f"  {idx}. [{finding.code}] {finding.message}"]
            if finding.cutoff is not None:
                parts.append(f"t_cut={finding.cutoff}")
            if finding.mode is not None:
                parts.append(f"mode={finding.mode}")
            if finding.perturbation is not None:
                parts.append(f"perturbation={finding.perturbation}")
            lines.append(" | ".join(parts))
            attr = finding.attribution
            if attr is not None:
                attr_parts: list[str] = []
                if attr.culprit_columns:
                    cols = ", ".join(str(c) for c in attr.culprit_columns)
                    attr_parts.append(f"culprit_columns=[{cols}]")
                if attr.max_leak_lag is not None:
                    attr_parts.append(f"max_leak_lag={attr.max_leak_lag}")
                if attr.first_corrupted_row is not None:
                    attr_parts.append(f"first_corrupted_row={attr.first_corrupted_row}")
                if attr.corrupted_rows_count:
                    attr_parts.append(f"corrupted_rows={attr.corrupted_rows_count}")
                if attr.max_abs_diff is not None:
                    attr_parts.append(f"max_abs_diff={attr.max_abs_diff:.6g}")
                if attr_parts:
                    lines.append("     attribution: " + ", ".join(attr_parts))
        return "\n".join(lines)
