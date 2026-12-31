"""Pillar 2: Point-in-Time (PIT) contract and revision snapshot auditing."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

import pandas as pd

from chronoguard.types import AuditResult, Finding

NaivePolicy = Literal["fail", "warn"]


def _normalize_timestamp_scalar(
    value: datetime | pd.Timestamp | str,
    *,
    naive_policy: NaivePolicy,
    label: str,
) -> tuple[pd.Timestamp, bool]:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"{label} must not be NaT.")
    if ts.tzinfo is None:
        if naive_policy == "fail":
            raise ValueError(f"{label} is timezone-naive ({ts!r}); UTC-aware timestamp required.")
        return ts.tz_localize("UTC"), True
    return ts.tz_convert("UTC"), False


def _normalize_timestamp_series(
    series: pd.Series[Any],
    *,
    naive_policy: NaivePolicy,
    col_name: str,
) -> tuple[pd.Series[Any], list[Finding], list[str]]:
    findings: list[Finding] = []
    warnings: list[str] = []

    if isinstance(series.dtype, pd.DatetimeTZDtype):
        utc_series = series.dt.tz_convert("UTC")
        return utc_series, findings, warnings

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        msg = f"Column '{col_name}' contains timezone-naive datetime values."
        if naive_policy == "fail":
            findings.append(
                Finding(
                    code="pit_naive_datetime",
                    message=msg,
                    details={"column": col_name},
                )
            )
            return series.dt.tz_localize("UTC"), findings, warnings
        warnings.append(msg)
        return series.dt.tz_localize("UTC"), findings, warnings

    # Object/string fallback: inspect each non-null element strictly.
    has_naive = False
    parsed: list[pd.Timestamp] = []
    for raw in series.tolist():
        if pd.isna(raw):
            parsed.append(pd.NaT)  # type: ignore[arg-type]
            continue
        ts = pd.Timestamp(raw)
        if pd.isna(ts):
            parsed.append(pd.NaT)  # type: ignore[arg-type]
            continue
        if ts.tzinfo is None:
            has_naive = True
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        parsed.append(ts)

    if has_naive:
        msg = f"Column '{col_name}' contains timezone-naive timestamp value(s)."
        if naive_policy == "fail":
            findings.append(
                Finding(
                    code="pit_naive_datetime",
                    message=msg,
                    details={"column": col_name},
                )
            )
        else:
            warnings.append(msg)

    return pd.Series(parsed, index=series.index, dtype="datetime64[ns, UTC]"), findings, warnings


def _dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hex digest for a DataFrame snapshot."""
    canonical = df.copy(deep=True).reset_index(drop=True)
    for col in canonical.columns:
        if isinstance(canonical[col].dtype, pd.DatetimeTZDtype):
            canonical[col] = (
                canonical[col].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            )
        elif pd.api.types.is_datetime64_any_dtype(canonical[col].dtype):
            canonical[col] = canonical[col].dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    payload = canonical.to_json(orient="split", date_format="iso", double_precision=15)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit_pit(
    df: pd.DataFrame,
    *,
    available_col: str = "available_at",
    decision_col: str = "decision_at",
    naive_policy: NaivePolicy = "fail",
    name: str = "pit_audit",
) -> AuditResult:
    """Verify that every row satisfies ``available_at <= decision_at`` in UTC."""
    if df.empty:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(Finding(code="empty_dataframe", message="Input DataFrame is empty."),),
            summary="Skipped: input DataFrame is empty.",
            metadata={"n_rows": 0},
        )

    missing = [col for col in (available_col, decision_col) if col not in df.columns]
    if missing:
        return AuditResult(
            name=name,
            status="failed",
            findings=(
                Finding(
                    code="pit_missing_columns",
                    message=f"Missing required timestamp column(s): {missing}.",
                    details={"missing_columns": missing},
                ),
            ),
            summary=f"Failed: missing required column(s) {missing}.",
            metadata={"n_rows": len(df), "missing_columns": missing},
        )

    avail_utc, avail_findings, avail_warnings = _normalize_timestamp_series(
        df[available_col], naive_policy=naive_policy, col_name=available_col
    )
    dec_utc, dec_findings, dec_warnings = _normalize_timestamp_series(
        df[decision_col], naive_policy=naive_policy, col_name=decision_col
    )
    findings: list[Finding] = [*avail_findings, *dec_findings]
    warnings: list[str] = [*avail_warnings, *dec_warnings]

    nat_avail = avail_utc.isna()
    nat_dec = dec_utc.isna()
    if bool(nat_avail.any()) or bool(nat_dec.any()):
        n_nat = int((nat_avail | nat_dec).sum())
        findings.append(
            Finding(
                code="pit_missing_timestamp",
                message=f"Found {n_nat} row(s) with null/NaT timestamps.",
                details={"nat_row_count": n_nat},
            )
        )

    comparable = (~nat_avail) & (~nat_dec)
    if bool(comparable.any()):
        violations = comparable & (avail_utc > dec_utc)
        n_violations = int(violations.sum())
        if n_violations > 0:
            bad_positions = [int(i) for i in violations.to_numpy().nonzero()[0]]
            max_lead = (avail_utc[violations] - dec_utc[violations]).max()
            findings.append(
                Finding(
                    code="pit_future_available",
                    message=(
                        f"{n_violations} row(s) have {available_col} > {decision_col} "
                        f"(max_lead={max_lead})."
                    ),
                    details={
                        "violation_count": n_violations,
                        "first_rows": bad_positions[:10],
                        "max_lead_seconds": float(max_lead.total_seconds()),
                    },
                )
            )

    metadata: dict[str, Any] = {
        "n_rows": len(df),
        "available_col": available_col,
        "decision_col": decision_col,
        "naive_policy": naive_policy,
    }
    if warnings:
        metadata["warnings"] = warnings

    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=f"Detected {len(findings)} PIT contract violation(s).",
            metadata=metadata,
        )

    return AuditResult(
        name=name,
        status="passed",
        findings=(),
        summary=f"Passed PIT contract audit across {len(df)} row(s).",
        metadata=metadata,
    )


def reconstruct_as_of(
    revisions_df: pd.DataFrame,
    as_of: datetime | pd.Timestamp | str,
    *,
    key_cols: Sequence[str] = ("entity_id", "period"),
    available_col: str = "available_at",
    revision_col: str = "revision_id",
    naive_policy: NaivePolicy = "fail",
) -> tuple[pd.DataFrame, str]:
    """Reconstruct the latest known snapshot as of ``as_of`` and return its SHA-256 hash."""
    required = [*key_cols, available_col, revision_col]
    missing = [col for col in required if col not in revisions_df.columns]
    if missing:
        raise ValueError(f"Missing required revision column(s): {missing}.")

    as_of_utc, _ = _normalize_timestamp_scalar(as_of, naive_policy=naive_policy, label="as_of")
    avail_utc, avail_findings, _ = _normalize_timestamp_series(
        revisions_df[available_col], naive_policy=naive_policy, col_name=available_col
    )
    if avail_findings:
        raise ValueError(avail_findings[0].message)

    work = revisions_df.copy(deep=True)
    work[available_col] = avail_utc
    eligible = work[work[available_col] <= as_of_utc].copy()
    if eligible.empty:
        return eligible.reset_index(drop=True), _dataframe_sha256(eligible)

    sort_cols = [*key_cols, available_col, revision_col]
    eligible = eligible.sort_values(by=sort_cols, kind="mergesort")
    latest = eligible.drop_duplicates(subset=list(key_cols), keep="last").reset_index(drop=True)
    return latest, _dataframe_sha256(latest)


def audit_revisions(
    revisions_df: pd.DataFrame,
    *,
    as_of: datetime | pd.Timestamp | str,
    snapshot_df: pd.DataFrame | None = None,
    key_cols: Sequence[str] = ("entity_id", "period"),
    available_col: str = "available_at",
    revision_col: str = "revision_id",
    naive_policy: NaivePolicy = "fail",
    name: str = "revision_audit",
) -> AuditResult:
    """Audit an append-only revision table and optional materialized ``as_of`` snapshot."""
    required = [*key_cols, available_col, revision_col]
    missing = [col for col in required if col not in revisions_df.columns]
    if missing:
        return AuditResult(
            name=name,
            status="failed",
            findings=(
                Finding(
                    code="pit_missing_columns",
                    message=f"Missing required revision column(s): {missing}.",
                    details={"missing_columns": missing},
                ),
            ),
            summary=f"Failed: missing required revision column(s) {missing}.",
            metadata={"missing_columns": missing},
        )

    try:
        as_of_utc, as_of_naive = _normalize_timestamp_scalar(
            as_of, naive_policy=naive_policy, label="as_of"
        )
    except ValueError as exc:
        return AuditResult(
            name=name,
            status="failed",
            findings=(Finding(code="pit_naive_datetime", message=str(exc)),),
            summary=f"Failed: {exc}",
        )

    _, findings, warnings = _normalize_timestamp_series(
        revisions_df[available_col], naive_policy=naive_policy, col_name=available_col
    )
    if as_of_naive:
        warnings.append("as_of timestamp was timezone-naive and localized to UTC.")

    metadata: dict[str, Any] = {
        "as_of": as_of_utc.isoformat(),
        "n_revisions": len(revisions_df),
        "key_cols": list(key_cols),
    }
    if warnings:
        metadata["warnings"] = warnings

    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=f"Detected {len(findings)} revision timestamp violation(s).",
            metadata=metadata,
        )

    expected_df, expected_hash = reconstruct_as_of(
        revisions_df,
        as_of_utc,
        key_cols=key_cols,
        available_col=available_col,
        revision_col=revision_col,
        naive_policy=naive_policy,
    )
    metadata["expected_sha256"] = expected_hash
    metadata["expected_rows"] = len(expected_df)

    if snapshot_df is not None:
        snap_missing = [col for col in required if col not in snapshot_df.columns]
        if snap_missing:
            findings.append(
                Finding(
                    code="pit_missing_columns",
                    message=f"Snapshot missing required column(s): {snap_missing}.",
                    details={"missing_columns": snap_missing},
                )
            )
        else:
            snap_avail, snap_findings, snap_warnings = _normalize_timestamp_series(
                snapshot_df[available_col], naive_policy=naive_policy, col_name=available_col
            )
            findings.extend(snap_findings)
            warnings.extend(snap_warnings)
            future_mask = snap_avail > as_of_utc
            n_future = int(future_mask.sum())
            if n_future > 0:
                findings.append(
                    Finding(
                        code="pit_restatement_leak",
                        message=(
                            f"Snapshot contains {n_future} row(s) with "
                            f"{available_col} > as_of ({as_of_utc.isoformat()})."
                        ),
                        details={"future_row_count": n_future},
                    )
                )

            snap_sorted = snapshot_df.copy(deep=True)
            snap_sorted[available_col] = snap_avail
            snap_sorted = snap_sorted.sort_values(
                by=[*key_cols, available_col, revision_col], kind="mergesort"
            ).reset_index(drop=True)
            snapshot_hash = _dataframe_sha256(snap_sorted)
            metadata["snapshot_sha256"] = snapshot_hash
            if snapshot_hash != expected_hash and n_future == 0:
                findings.append(
                    Finding(
                        code="pit_snapshot_mismatch",
                        message=(
                            f"Snapshot SHA-256 ({snapshot_hash[:12]}...) does not match "
                            f"expected as_of reconstruction ({expected_hash[:12]}...)."
                        ),
                        details={
                            "expected_sha256": expected_hash,
                            "snapshot_sha256": snapshot_hash,
                        },
                    )
                )

    if warnings:
        metadata["warnings"] = warnings

    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=f"Detected {len(findings)} revision/restatement violation(s).",
            metadata=metadata,
        )

    return AuditResult(
        name=name,
        status="passed",
        findings=(),
        summary=(
            f"Passed revision audit as of {as_of_utc.isoformat()} "
            f"(sha256={expected_hash[:12]}...)."
        ),
        metadata=metadata,
    )


def assert_pit_valid(
    df: pd.DataFrame,
    *,
    available_col: str = "available_at",
    decision_col: str = "decision_at",
    naive_policy: NaivePolicy = "fail",
    name: str = "pit_audit",
) -> AuditResult:
    """Assert that a table satisfies the Point-in-Time timestamp contract."""
    result = audit_pit(
        df,
        available_col=available_col,
        decision_col=decision_col,
        naive_policy=naive_policy,
        name=name,
    )
    if result.status != "passed":
        raise AssertionError(result.format_report())
    return result
