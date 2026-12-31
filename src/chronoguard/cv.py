"""Pillar 3: Purged/embargoed CV split and fit-before-split auditing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from chronoguard.types import AuditResult, Finding

SplitPair = tuple[Sequence[int] | np.ndarray[Any, Any], Sequence[int] | np.ndarray[Any, Any]]


def _resolve_splits(
    splits: Iterable[SplitPair] | Any,
    *,
    n_samples: int | None,
) -> list[tuple[np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.intp]]]]:
    if hasattr(splits, "split") and callable(splits.split):
        if n_samples is None:
            raise ValueError("n_samples is required when passing a scikit-learn splitter.")
        raw_iter = splits.split(np.arange(n_samples))
    else:
        raw_iter = splits

    resolved: list[
        tuple[np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.intp]]]
    ] = []
    for train_idx, val_idx in raw_iter:
        tr = np.asarray(train_idx, dtype=np.intp).ravel()
        va = np.asarray(val_idx, dtype=np.intp).ravel()
        resolved.append((tr, va))
    return resolved


def _as_position_series(
    values: Sequence[Any] | pd.Series[Any] | pd.Index[Any] | np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    if isinstance(values, (pd.DatetimeIndex, pd.Series)) and (
        pd.api.types.is_datetime64_any_dtype(values.dtype)
    ):
        idx = pd.DatetimeIndex(values)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        return idx.to_numpy(dtype="datetime64[ns]")
    return np.asarray(values)


def _is_datetime_array(arr: np.ndarray[Any, Any]) -> bool:
    return bool(np.issubdtype(arr.dtype, np.datetime64))


def audit_splits(
    splits: Iterable[SplitPair] | Any,
    *,
    n_samples: int | None = None,
    timestamps: Sequence[Any] | pd.Index[Any] | np.ndarray[Any, Any] | None = None,
    t1: Sequence[Any] | pd.Index[Any] | np.ndarray[Any, Any] | None = None,
    horizon: int | timedelta | pd.Timedelta | None = None,
    embargo: int | timedelta | pd.Timedelta = 0,
    allow_purged_future_train: bool = False,
    name: str = "cv_split_audit",
) -> AuditResult:
    """Audit time-series CV splits for overlap, reversal, purge, and embargo leaks."""
    resolved = _resolve_splits(splits, n_samples=n_samples)
    if not resolved:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(Finding(code="no_splits", message="Split iterator yielded zero folds."),),
            summary="Skipped: zero CV folds provided.",
        )

    pos = _as_position_series(timestamps) if timestamps is not None else None
    end_times = _as_position_series(t1) if t1 is not None else None
    use_dt = pos is not None and _is_datetime_array(pos)

    h_delta: pd.Timedelta | int | None = (
        (pd.Timedelta(horizon) if use_dt else int(horizon))  # type: ignore[arg-type]
        if horizon is not None
        else None
    )

    embargo_val: pd.Timedelta | int
    if use_dt:
        embargo_val = pd.Timedelta(embargo) if not isinstance(embargo, int) else pd.Timedelta(0)
        if isinstance(embargo, int) and embargo != 0:
            raise ValueError(
                "Use timedelta/pd.Timedelta for embargo when timestamps are datetimes."
            )
    else:
        embargo_val = int(embargo) if isinstance(embargo, int) else 0

    findings: list[Finding] = []
    for fold_idx, (tr, va) in enumerate(resolved):
        if tr.size == 0 or va.size == 0:
            findings.append(
                Finding(
                    code="cv_empty_fold",
                    message=(
                        f"Fold {fold_idx} has an empty train ({tr.size}) or val ({va.size}) set."
                    ),
                    details={
                        "fold": fold_idx,
                        "train_size": int(tr.size),
                        "val_size": int(va.size),
                    },
                )
            )
            continue

        overlap = np.intersect1d(tr, va)
        if overlap.size > 0:
            findings.append(
                Finding(
                    code="cv_overlap",
                    message=f"Fold {fold_idx} has {overlap.size} overlapping train/val index(es).",
                    details={"fold": fold_idx, "overlap_count": int(overlap.size)},
                )
            )

        tr_start = pos[tr] if pos is not None else tr
        va_start = pos[va] if pos is not None else va
        va_min = np.min(va_start)
        va_max = np.max(va_start)

        # Check time reversal unless caller explicitly allows post-validation purged training folds.
        if not allow_purged_future_train:
            future_train = tr_start > va_min
            # Ignore pure overlap already reported.
            if bool(np.any(future_train & (tr_start > va_max))):
                n_rev = int(np.sum(tr_start > va_max))
                findings.append(
                    Finding(
                        code="cv_time_reversal",
                        message=(
                            f"Fold {fold_idx} has {n_rev} training sample(s) "
                            "located after validation end."
                        ),
                        details={"fold": fold_idx, "reversed_count": n_rev},
                    )
                )

        # Compute effective label end time for each training sample.
        if end_times is not None:
            tr_end = end_times[tr]
        elif h_delta is not None:
            tr_end = tr_start + h_delta
        else:
            tr_end = None

        if tr_end is not None:
            # Purge violation: training label interval [tr_start, tr_end] overlaps [va_min, va_max].
            purge_viol = (tr_start <= va_max) & (tr_end >= va_min)
            # Exclude exact index overlaps (already reported separately).
            if overlap.size > 0:
                purge_viol = purge_viol & (~np.isin(tr, overlap))
            if bool(np.any(purge_viol)):
                n_purge = int(np.sum(purge_viol))
                findings.append(
                    Finding(
                        code="cv_purge_leak",
                        message=(
                            f"Fold {fold_idx} has {n_purge} training sample(s) whose label "
                            "horizon overlaps the validation window."
                        ),
                        details={"fold": fold_idx, "purge_violation_count": n_purge},
                    )
                )

        # Embargo violation: training sample falls in (va_max, va_max + embargo].
        has_embargo = (
            embargo_val > pd.Timedelta(0)
            if isinstance(embargo_val, pd.Timedelta)
            else embargo_val > 0
        )
        if has_embargo:
            embargo_end = va_max + embargo_val
            embargo_viol = (tr_start > va_max) & (tr_start <= embargo_end)
            if bool(np.any(embargo_viol)):
                n_emb = int(np.sum(embargo_viol))
                findings.append(
                    Finding(
                        code="cv_embargo_leak",
                        message=(
                            f"Fold {fold_idx} has {n_emb} training sample(s) inside "
                            f"the embargo window ({embargo_val})."
                        ),
                        details={"fold": fold_idx, "embargo_violation_count": n_emb},
                    )
                )

    metadata: dict[str, Any] = {
        "n_folds": len(resolved),
        "has_t1": t1 is not None,
        "horizon": str(horizon) if horizon is not None else None,
        "embargo": str(embargo),
    }
    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=(
                f"Detected {len(findings)} CV split violation(s) across {len(resolved)} fold(s)."
            ),
            metadata=metadata,
        )

    return AuditResult(
        name=name,
        status="passed",
        findings=(),
        summary=f"Passed CV split audit across {len(resolved)} fold(s).",
        metadata=metadata,
    )


def assert_splits_purged(
    splits: Iterable[SplitPair] | Any,
    *,
    n_samples: int | None = None,
    timestamps: Sequence[Any] | pd.Index[Any] | np.ndarray[Any, Any] | None = None,
    t1: Sequence[Any] | pd.Index[Any] | np.ndarray[Any, Any] | None = None,
    horizon: int | timedelta | pd.Timedelta | None = None,
    embargo: int | timedelta | pd.Timedelta = 0,
    allow_purged_future_train: bool = False,
    name: str = "cv_split_audit",
) -> AuditResult:
    """Assert that CV splits are free of overlap, reversal, purge, and embargo leakage."""
    result = audit_splits(
        splits,
        n_samples=n_samples,
        timestamps=timestamps,
        t1=t1,
        horizon=horizon,
        embargo=embargo,
        allow_purged_future_train=allow_purged_future_train,
        name=name,
    )
    if result.status != "passed":
        raise AssertionError(result.format_report())
    return result


def audit_pipeline_fit(
    pipeline: Any,
    X: pd.DataFrame | np.ndarray[Any, Any],
    *,
    y: pd.Series[Any] | np.ndarray[Any, Any] | None = None,
    splitter: Iterable[SplitPair] | Any | None = None,
    atol: float = 0.0,
    rtol: float = 0.0,
    name: str = "pipeline_fit_audit",
) -> AuditResult:
    """Detect fit-before-split leakage by comparing full-fit vs. train-only-fit outputs."""
    try:
        from sklearn.base import clone
    except ImportError:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(
                Finding(
                    code="sklearn_not_installed",
                    message="scikit-learn is required for audit_pipeline_fit.",
                ),
            ),
            summary="Skipped: scikit-learn optional dependency is not installed.",
        )

    n = len(X)
    if n < 4:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(
                Finding(
                    code="insufficient_rows",
                    message=f"Need at least 4 rows, got {n}.",
                ),
            ),
            summary=f"Skipped: insufficient rows ({n}).",
        )

    if splitter is None:
        split_idx = n // 2
        resolved = [
            (
                np.arange(0, split_idx, dtype=np.intp),
                np.arange(split_idx, n, dtype=np.intp),
            )
        ]
    else:
        resolved = _resolve_splits(splitter, n_samples=n)

    def _slice(obj: Any, idx: np.ndarray[Any, np.dtype[np.intp]]) -> Any:
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            return obj.iloc[idx]
        return obj[idx]

    findings: list[Finding] = []
    for fold_idx, (tr, va) in enumerate(resolved):
        x_tr = _slice(X, tr)
        x_va = _slice(X, va)
        y_tr = _slice(y, tr) if y is not None else None

        full_model = clone(pipeline)
        fold_model = clone(pipeline)

        if y is not None:
            full_model.fit(X, y)
            fold_model.fit(x_tr, y_tr)
        else:
            full_model.fit(X)
            fold_model.fit(x_tr)

        if hasattr(full_model, "transform"):
            full_out = np.asarray(full_model.transform(x_va), dtype=np.float64)
            fold_out = np.asarray(fold_model.transform(x_va), dtype=np.float64)
        else:
            full_out = np.asarray(full_model.predict(x_va), dtype=np.float64)
            fold_out = np.asarray(fold_model.predict(x_va), dtype=np.float64)

        if not np.allclose(full_out, fold_out, atol=atol, rtol=rtol, equal_nan=True):
            max_diff = float(np.nanmax(np.abs(full_out - fold_out)))
            findings.append(
                Finding(
                    code="fit_before_split_sensitivity",
                    message=(
                        f"Fold {fold_idx}: full-dataset fit diverges from train-only fit "
                        f"(max_abs_diff={max_diff:.6g}). Never fit this pipeline before splitting."
                    ),
                    details={"fold": fold_idx, "max_abs_diff": max_diff},
                )
            )

    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=(
                "Pipeline outputs depend on validation data when fitted before splitting "
                f"({len(findings)} fold(s))."
            ),
            metadata={"n_folds": len(resolved)},
        )

    return AuditResult(
        name=name,
        status="passed",
        findings=(),
        summary="Pipeline outputs are invariant to pre-split fitting across checked fold(s).",
        metadata={"n_folds": len(resolved)},
    )
