"""Pillar 1: Causal prefix truncation, future perturbation, and root-cause attribution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from chronoguard.types import Attribution, AuditResult, Finding

if TYPE_CHECKING:
    SeriesLike: TypeAlias = pd.Series[Any]
else:
    SeriesLike: TypeAlias = pd.Series

ArrayLike2D: TypeAlias = pd.DataFrame | NDArray[Any]
OutputLike: TypeAlias = pd.DataFrame | SeriesLike | NDArray[Any]
TransformFn: TypeAlias = Callable[[Any], OutputLike]
CausalMode: TypeAlias = Literal["perturbation", "truncation"]
PerturbationKind: TypeAlias = Literal["extreme", "noise", "sign_flip", "nan"]

DEFAULT_MODES: tuple[CausalMode, ...] = ("perturbation", "truncation")
DEFAULT_PERTURBATIONS: tuple[PerturbationKind, ...] = ("extreme", "noise", "sign_flip", "nan")
FINITE_PERTURBATIONS: tuple[PerturbationKind, ...] = ("extreme", "noise", "sign_flip")


def _n_rows(x: ArrayLike2D) -> int:
    return len(x)


def _column_labels(x: ArrayLike2D) -> list[str | int]:
    if isinstance(x, pd.DataFrame):
        return [col if isinstance(col, (str, int)) else str(col) for col in x.columns]
    arr = np.asarray(x)
    if arr.ndim == 1:
        return [0]
    return list(range(int(arr.shape[1])))


def _numeric_column_labels(x: ArrayLike2D) -> list[str | int]:
    if isinstance(x, pd.DataFrame):
        return [
            col if isinstance(col, (str, int)) else str(col)
            for col in x.select_dtypes(include=[np.number]).columns
        ]
    arr = np.asarray(x)
    if arr.ndim == 1:
        return [0] if np.issubdtype(arr.dtype, np.number) else []
    return list(range(int(arr.shape[1]))) if np.issubdtype(arr.dtype, np.number) else []


def _copy_input(x: ArrayLike2D) -> ArrayLike2D:
    if isinstance(x, pd.DataFrame):
        return x.copy(deep=True)
    return np.array(x, copy=True)


def _slice_prefix(x: ArrayLike2D, t_cut: int) -> ArrayLike2D:
    if isinstance(x, pd.DataFrame):
        return x.iloc[:t_cut].copy(deep=True)
    return np.array(x[:t_cut], copy=True)


def _to_2d_array(out: OutputLike) -> NDArray[Any]:
    if isinstance(out, pd.DataFrame):
        arr = out.to_numpy()
    elif isinstance(out, pd.Series):
        arr = out.to_numpy().reshape(-1, 1)
    else:
        arr = np.asarray(out)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
    return arr


def _perturb_array_slice(
    values: NDArray[Any],
    start: int,
    kind: PerturbationKind,
    rng: np.random.Generator,
) -> NDArray[Any]:
    if start >= values.shape[0]:
        return values
    out = np.asarray(values, dtype=np.float64).copy()
    target = out[start:]
    finite_mask = np.isfinite(out)
    finite_vals = out[finite_mask]
    scale = float(np.nanstd(finite_vals)) if finite_vals.size > 0 else 1.0
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0

    if kind == "extreme":
        mag = max(abs(float(np.nanmax(np.abs(finite_vals)))) if finite_vals.size > 0 else 1.0, 1.0)
        offset = max(mag * 1e6, 1e6)
        # Alternate sign to avoid constant-shift cancellation in some estimators.
        signs = np.where(np.arange(target.size) % 2 == 0, 1.0, -1.0).reshape(target.shape)
        out[start:] = signs * offset
    elif kind == "noise":
        noise = rng.normal(loc=0.0, scale=scale * 1e3, size=target.shape)
        base = np.where(np.isfinite(target), target, 0.0)
        out[start:] = base + noise
    elif kind == "sign_flip":
        out[start:] = np.where(target == 0.0, -1.0, -target)
    elif kind == "nan":
        out[start:] = np.nan
    else:
        raise ValueError(f"Unsupported perturbation kind: {kind!r}")
    return out


def _perturb_future(
    x: ArrayLike2D,
    start: int,
    kind: PerturbationKind,
    rng: np.random.Generator,
    columns: Sequence[str | int] | None = None,
) -> ArrayLike2D:
    if isinstance(x, pd.DataFrame):
        df = x.copy(deep=True)
        target_cols = (
            list(columns) if columns is not None else _numeric_column_labels(df)
        )
        for col in target_cols:
            if col not in df.columns:
                continue
            series = df[col]
            if not pd.api.types.is_numeric_dtype(series.dtype):
                continue
            perturbed = _perturb_array_slice(series.to_numpy(dtype=np.float64), start, kind, rng)
            df[col] = pd.Series(perturbed, index=df.index, dtype=np.float64)
        return df

    arr = np.array(x, copy=True)
    if arr.ndim == 1:
        if columns is None or 0 in columns:
            return _perturb_array_slice(arr, start, kind, rng)
        return arr

    if not np.issubdtype(arr.dtype, np.number):
        return arr
    out = np.asarray(arr, dtype=np.float64).copy()
    col_indices = (
        [int(c) for c in columns] if columns is not None else list(range(int(out.shape[1])))
    )
    for col_idx in col_indices:
        if 0 <= col_idx < out.shape[1]:
            out[:, col_idx] = _perturb_array_slice(out[:, col_idx], start, kind, rng)
    return out


def _select_cutoffs(n: int, cutoffs: Sequence[int] | None) -> list[int]:
    if cutoffs is not None:
        unique_sorted = sorted({int(c) for c in cutoffs})
        for c in unique_sorted:
            if c <= 0 or c >= n:
                raise ValueError(f"Cutoff {c} out of valid range (1 <= t_cut < {n}).")
        return unique_sorted

    candidates = [max(1, n // 4), n // 2, min(n - 1, (3 * n) // 4)]
    return sorted({c for c in candidates if 0 < c < n})


def _diff_prefix(
    baseline: NDArray[Any],
    candidate: NDArray[Any],
    t_cut: int,
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, int | None, int, float | None, str | None]:
    if baseline.shape[0] < t_cut:
        return (
            True,
            None,
            0,
            None,
            f"Baseline output has fewer rows ({baseline.shape[0]}) than t_cut ({t_cut}).",
        )
    if candidate.shape[0] < t_cut:
        return (
            True,
            None,
            0,
            None,
            f"Candidate output has fewer rows ({candidate.shape[0]}) than t_cut ({t_cut}).",
        )
    if baseline.shape[1:] != candidate.shape[1:]:
        return (
            True,
            None,
            0,
            None,
            f"Output shape mismatch: baseline {baseline.shape[1:]} vs "
            f"candidate {candidate.shape[1:]}.",
        )

    b_pre = baseline[:t_cut]
    c_pre = candidate[:t_cut]

    if np.issubdtype(b_pre.dtype, np.number) and np.issubdtype(c_pre.dtype, np.number):
        bf = np.asarray(b_pre, dtype=np.float64)
        cf = np.asarray(c_pre, dtype=np.float64)
        equal_mask = np.isclose(bf, cf, rtol=rtol, atol=atol, equal_nan=True)
        diff_mask = ~equal_mask
        if not np.any(diff_mask):
            return False, None, 0, 0.0, None
        row_diff = np.any(diff_mask, axis=tuple(range(1, diff_mask.ndim)))
        diff_rows = np.flatnonzero(row_diff)
        first_row = int(diff_rows[0])
        corrupted_count = int(diff_rows.size)
        # NaN mismatch counts as infinite difference so it is never hidden as 0.0.
        nan_mismatch = np.isnan(bf[diff_mask]) != np.isnan(cf[diff_mask])
        if np.any(nan_mismatch):
            max_abs = float("inf")
        else:
            max_abs = float(np.max(np.abs(bf[diff_mask] - cf[diff_mask])))
        return True, first_row, corrupted_count, max_abs, None

    diff_mask = b_pre != c_pre
    if not np.any(diff_mask):
        return False, None, 0, None, None
    row_diff = np.any(diff_mask, axis=tuple(range(1, diff_mask.ndim)))
    diff_rows = np.flatnonzero(row_diff)
    return True, int(diff_rows[0]), int(diff_rows.size), None, None


def _attribute_violation(
    fn: TransformFn,
    x: ArrayLike2D,
    baseline: NDArray[Any],
    t_cut: int,
    kind: PerturbationKind,
    *,
    atol: float,
    rtol: float,
    seed: int,
    first_row: int | None,
    corrupted_count: int,
    max_abs: float | None,
) -> Attribution:
    n = _n_rows(x)
    num_cols = _numeric_column_labels(x)

    # 1. Identify which individual input columns trigger leakage when perturbed.
    culprits: list[str | int] = []
    if len(num_cols) > 1:
        for col in num_cols:
            col_rng = np.random.default_rng(seed)
            perturbed = _perturb_future(x, t_cut, kind, col_rng, columns=[col])
            cand = _to_2d_array(fn(perturbed))
            violated, _, _, _, _ = _diff_prefix(baseline, cand, t_cut, atol=atol, rtol=rtol)
            if violated:
                culprits.append(col)
    elif len(num_cols) == 1:
        culprits = list(num_cols)

    # 2. Estimate maximum leak lag using binary search over future start index.
    def _leaks_from(start: int) -> tuple[bool, int | None]:
        lag_rng = np.random.default_rng(seed)
        perturbed = _perturb_future(x, start, kind, lag_rng)
        cand = _to_2d_array(fn(perturbed))
        violated, f_row, _, _, _ = _diff_prefix(baseline, cand, t_cut, atol=atol, rtol=rtol)
        return violated, f_row

    max_leak_lag: int | None = None
    lo, hi = t_cut, n - 1
    best_start: int | None = None
    best_row: int | None = first_row
    while lo <= hi:
        mid = (lo + hi) // 2
        leaked, f_row = _leaks_from(mid)
        if leaked:
            best_start = mid
            best_row = f_row
            lo = mid + 1
        else:
            hi = mid - 1

    if best_start is not None and best_row is not None:
        max_leak_lag = int(best_start - best_row)

    return Attribution(
        culprit_columns=tuple(culprits),
        max_leak_lag=max_leak_lag,
        first_corrupted_row=first_row,
        corrupted_rows_count=corrupted_count,
        max_abs_diff=max_abs,
    )


def audit_causal(
    fn: TransformFn,
    X: ArrayLike2D,
    *,
    cutoffs: Sequence[int] | None = None,
    modes: Sequence[CausalMode] = DEFAULT_MODES,
    perturbations: Sequence[PerturbationKind] = DEFAULT_PERTURBATIONS,
    atol: float = 0.0,
    rtol: float = 0.0,
    attribute: bool = True,
    seed: int = 0,
    name: str = "causal_audit",
) -> AuditResult:
    """Audit a transform/predict callable for lookahead leakage.

    Checks future perturbation invariance and prefix truncation invariance across
    one or more cutoff indices ``t_cut``.
    """
    n = _n_rows(X)
    if n < 2:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(
                Finding(
                    code="insufficient_rows",
                    message=f"Need at least 2 rows to run causal audit, got {n}.",
                ),
            ),
            summary=f"Skipped: insufficient rows ({n}).",
            metadata={"n_rows": n},
        )

    if not modes:
        raise ValueError("modes must contain at least one check mode.")

    if not _numeric_column_labels(X) and "perturbation" in modes:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(
                Finding(
                    code="no_numeric_columns",
                    message="Input contains no numeric columns to perturb.",
                ),
            ),
            summary="Skipped: input contains no numeric columns.",
            metadata={"n_rows": n, "columns": _column_labels(X)},
        )

    selected_cutoffs = _select_cutoffs(n, cutoffs)
    if not selected_cutoffs:
        return AuditResult(
            name=name,
            status="skipped",
            findings=(
                Finding(
                    code="no_cutoffs",
                    message="No valid cutoff indices could be selected.",
                ),
            ),
            summary="Skipped: no valid cutoffs.",
            metadata={"n_rows": n},
        )

    baseline_out = _to_2d_array(fn(_copy_input(X)))
    if baseline_out.shape[0] != n:
        return AuditResult(
            name=name,
            status="failed",
            findings=(
                Finding(
                    code="output_length_mismatch",
                    message=(
                        f"Transform returned {baseline_out.shape[0]} rows for input of {n} rows."
                    ),
                ),
            ),
            summary="Failed: output row count does not match input row count.",
            metadata={"n_rows": n, "output_rows": int(baseline_out.shape[0])},
        )

    findings: list[Finding] = []
    for t_cut in selected_cutoffs:
        if "perturbation" in modes:
            for kind in perturbations:
                rng = np.random.default_rng(seed)
                perturbed_x = _perturb_future(X, t_cut, kind, rng)
                try:
                    cand_out = _to_2d_array(fn(perturbed_x))
                except ValueError as exc:
                    if kind == "nan":
                        raise ValueError(
                            f"Transform raised ValueError during 'nan' perturbation at "
                            f"t_cut={t_cut}: {exc}. If your function requires strictly finite "
                            f"inputs (e.g., sklearn/scipy), pass "
                            f"perturbations=FINITE_PERTURBATIONS."
                        ) from exc
                    raise
                violated, first_row, count, max_abs, err_msg = _diff_prefix(
                    baseline_out, cand_out, t_cut, atol=atol, rtol=rtol
                )
                if violated:
                    attr: Attribution | None = None
                    if attribute and err_msg is None:
                        attr = _attribute_violation(
                            fn,
                            X,
                            baseline_out,
                            t_cut,
                            kind,
                            atol=atol,
                            rtol=rtol,
                            seed=seed,
                            first_row=first_row,
                            corrupted_count=count,
                            max_abs=max_abs,
                        )
                    msg = (
                        err_msg
                        if err_msg is not None
                        else f"Prefix output [0:{t_cut}) changed under future {kind} perturbation."
                    )
                    findings.append(
                        Finding(
                            code="future_perturbation_leak",
                            message=msg,
                            cutoff=t_cut,
                            mode="perturbation",
                            perturbation=kind,
                            attribution=attr,
                        )
                    )
                    break  # One perturbation hit per cutoff is sufficient for clear reporting.

        if "truncation" in modes:
            prefix_x = _slice_prefix(X, t_cut)
            cand_out = _to_2d_array(fn(prefix_x))
            violated, first_row, count, max_abs, err_msg = _diff_prefix(
                baseline_out, cand_out, t_cut, atol=atol, rtol=rtol
            )
            if violated:
                attr = (
                    Attribution(
                        first_corrupted_row=first_row,
                        corrupted_rows_count=count,
                        max_abs_diff=max_abs,
                    )
                    if err_msg is None
                    else None
                )
                msg = (
                    err_msg
                    if err_msg is not None
                    else (
                        f"Prefix output [0:{t_cut}) changed when "
                        f"rows [{t_cut}:{n}) were truncated."
                    )
                )
                findings.append(
                    Finding(
                        code="prefix_truncation_leak",
                        message=msg,
                        cutoff=t_cut,
                        mode="truncation",
                        attribution=attr,
                    )
                )

    metadata: dict[str, Any] = {
        "n_rows": n,
        "cutoffs": selected_cutoffs,
        "modes": list(modes),
        "perturbations": list(perturbations),
        "atol": atol,
        "rtol": rtol,
    }
    if findings:
        return AuditResult(
            name=name,
            status="failed",
            findings=tuple(findings),
            summary=f"Detected {len(findings)} causal leakage violation(s).",
            metadata=metadata,
        )

    return AuditResult(
        name=name,
        status="passed",
        findings=(),
        summary=f"Passed causal audit across {len(selected_cutoffs)} cutoff(s).",
        metadata=metadata,
    )


def assert_causal(
    fn: TransformFn,
    X: ArrayLike2D,
    *,
    cutoffs: Sequence[int] | None = None,
    modes: Sequence[CausalMode] = DEFAULT_MODES,
    perturbations: Sequence[PerturbationKind] = DEFAULT_PERTURBATIONS,
    atol: float = 0.0,
    rtol: float = 0.0,
    attribute: bool = True,
    seed: int = 0,
    name: str = "causal_audit",
) -> AuditResult:
    """Assert that a transform/predict callable is causally invariant."""
    result = audit_causal(
        fn,
        X,
        cutoffs=cutoffs,
        modes=modes,
        perturbations=perturbations,
        atol=atol,
        rtol=rtol,
        attribute=attribute,
        seed=seed,
        name=name,
    )
    if result.status != "passed":
        raise AssertionError(result.format_report())
    return result
