"""Human-readable (Markdown/console) and machine-readable (JSON) report renderers."""

from __future__ import annotations

import json
from collections.abc import Sequence

from chronoguard.types import AuditResult


def to_json(result: AuditResult, *, indent: int = 2) -> str:
    """Serialize an AuditResult to formatted JSON."""
    return result.to_json(indent=indent)


def results_to_json(results: Sequence[AuditResult], *, indent: int = 2) -> str:
    """Serialize multiple AuditResults to a formatted JSON array."""
    return json.dumps([r.to_dict() for r in results], indent=indent, ensure_ascii=False)


def to_markdown(result: AuditResult) -> str:
    """Render a single AuditResult as Markdown."""
    icon = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[result.status]
    lines = [
        f"### [{icon}] `{result.name}`",
        "",
        result.summary,
    ]
    if result.findings:
        lines.extend(["", "| # | Code | Message | Attribution |", "| ---: | :--- | :--- | :--- |"])
        for idx, finding in enumerate(result.findings, start=1):
            attr_text = "-"
            attr = finding.attribution
            if attr is not None:
                parts: list[str] = []
                if attr.culprit_columns:
                    cols = ", ".join(str(c) for c in attr.culprit_columns)
                    parts.append(f"cols=[{cols}]")
                if attr.max_leak_lag is not None:
                    parts.append(f"max_lag={attr.max_leak_lag}")
                if attr.first_corrupted_row is not None:
                    parts.append(f"first_row={attr.first_corrupted_row}")
                if attr.max_abs_diff is not None:
                    parts.append(f"max_diff={attr.max_abs_diff:.4g}")
                if parts:
                    attr_text = ", ".join(parts)
            safe_msg = finding.message.replace("|", "\\|")
            lines.append(f"| {idx} | `{finding.code}` | {safe_msg} | {attr_text} |")
    return "\n".join(lines)


def render_summary_table(results: Sequence[AuditResult]) -> str:
    """Render a concise Markdown summary table for multiple AuditResults."""
    lines = [
        "| Audit | Status | Findings | Summary |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for r in results:
        safe_summary = r.summary.replace("|", "\\|")
        lines.append(
            f"| `{r.name}` | **{r.status.upper()}** | {len(r.findings)} | {safe_summary} |"
        )
    return "\n".join(lines)
