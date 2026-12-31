"""Built-in causal leakage specimens and negative controls for self-verification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from chronoguard.causal import TransformFn
from chronoguard.types import AuditResult, AuditStatus


@dataclass(frozen=True)
class CausalSpecimen:
    """Single causal audit specimen with expected outcome and attribution assertions."""

    name: str
    expected_status: AuditStatus
    fn: TransformFn
    make_input: Callable[[], pd.DataFrame]
    description: str
    expected_culprit_columns: tuple[str | int, ...] | None = None
    expected_max_leak_lag: int | None = None
    cutoffs: tuple[int, ...] | None = None
    requires_sklearn: bool = False


def make_sample_dataframe(n: int = 80, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic multi-column numeric time-series DataFrame."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    a = np.cumsum(rng.normal(0.0, 1.0, size=n)) + 10.0
    b = rng.normal(5.0, 2.0, size=n)
    c = np.sin(np.linspace(0.0, 8.0, n)) * 3.0
    return pd.DataFrame({"a": a, "b": b, "c": c}, index=idx)


def _make_bfill_dataframe() -> pd.DataFrame:
    df = make_sample_dataframe(n=80, seed=7)
    # Place NaNs immediately before default cutoffs (20, 40, 60) so bfill pulls future values.
    df.iloc[19, 0] = np.nan
    df.iloc[39, 0] = np.nan
    df.iloc[59, 0] = np.nan
    return df


def _future_shift(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].shift(-1)}, index=df.index)


def _centered_rolling(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].rolling(window=5, center=True).mean()}, index=df.index)


def _bfill_leak(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].bfill()}, index=df.index)


def _global_zscore(df: pd.DataFrame) -> pd.DataFrame:
    s = df["a"]
    return pd.DataFrame({"y": (s - s.mean()) / s.std(ddof=0)}, index=df.index)


def _single_col_future_leak(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feat_a": df["a"].shift(1),
            "feat_b_leak": df["b"].shift(-1),
            "feat_c": df["c"].rolling(window=3, center=False).mean(),
        },
        index=df.index,
    )


def _global_scaler_sklearn(df: pd.DataFrame) -> pd.DataFrame:
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(df)
    return pd.DataFrame(scaled, index=df.index, columns=df.columns)


def _causal_lag(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].shift(1)}, index=df.index)


def _causal_rolling(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].rolling(window=5, center=False).mean()}, index=df.index)


def _causal_expanding_zscore(df: pd.DataFrame) -> pd.DataFrame:
    s = df["a"]
    mean = s.expanding(min_periods=2).mean()
    std = s.expanding(min_periods=2).std(ddof=0)
    return pd.DataFrame({"y": (s - mean) / std.replace(0.0, np.nan)}, index=df.index)


def _causal_ffill(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].ffill()}, index=df.index)


def get_causal_specimens(*, include_sklearn: bool = True) -> list[CausalSpecimen]:
    """Return all built-in causal leakage specimens and negative controls."""
    specimens: list[CausalSpecimen] = [
        # --- Positive controls (known leaks; must FAIL) ---
        CausalSpecimen(
            name="future_shift",
            expected_status="failed",
            fn=_future_shift,
            make_input=make_sample_dataframe,
            description="1-step lookahead via shift(-1).",
            expected_culprit_columns=("a",),
            expected_max_leak_lag=1,
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="centered_rolling",
            expected_status="failed",
            fn=_centered_rolling,
            make_input=make_sample_dataframe,
            description="Symmetric rolling window with center=True.",
            expected_culprit_columns=("a",),
            expected_max_leak_lag=2,
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="bfill_leak",
            expected_status="failed",
            fn=_bfill_leak,
            make_input=_make_bfill_dataframe,
            description="Backward fill pulling future observations into past NaNs.",
            expected_culprit_columns=("a",),
            expected_max_leak_lag=1,
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="global_zscore",
            expected_status="failed",
            fn=_global_zscore,
            make_input=make_sample_dataframe,
            description="Full-series mean/std normalization.",
            expected_culprit_columns=("a",),
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="single_col_future_leak",
            expected_status="failed",
            fn=_single_col_future_leak,
            make_input=make_sample_dataframe,
            description="Only column 'b' leaks 1 step from the future.",
            expected_culprit_columns=("b",),
            expected_max_leak_lag=1,
            cutoffs=(20, 40, 60),
        ),
        # --- Negative controls (valid causal transforms; must PASS) ---
        CausalSpecimen(
            name="causal_lag",
            expected_status="passed",
            fn=_causal_lag,
            make_input=make_sample_dataframe,
            description="Valid past-only lag via shift(1).",
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="causal_rolling",
            expected_status="passed",
            fn=_causal_rolling,
            make_input=make_sample_dataframe,
            description="Valid backward-looking rolling mean (center=False).",
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="causal_expanding_zscore",
            expected_status="passed",
            fn=_causal_expanding_zscore,
            make_input=make_sample_dataframe,
            description="Valid expanding-window causal z-score normalization.",
            cutoffs=(20, 40, 60),
        ),
        CausalSpecimen(
            name="causal_ffill",
            expected_status="passed",
            fn=_causal_ffill,
            make_input=_make_bfill_dataframe,
            description="Valid forward fill using only past observations.",
            cutoffs=(20, 40, 60),
        ),
    ]

    if include_sklearn:
        specimens.append(
            CausalSpecimen(
                name="global_scaler_sklearn",
                expected_status="failed",
                fn=_global_scaler_sklearn,
                make_input=make_sample_dataframe,
                description="Full-dataset scikit-learn StandardScaler fit_transform.",
                cutoffs=(20, 40, 60),
                requires_sklearn=True,
            )
        )

    return specimens


@dataclass(frozen=True)
class AuditSpecimen:
    """Generic audit specimen returning an AuditResult (used for PIT and CV Leak Zoo)."""

    name: str
    expected_status: AuditStatus
    expected_code: str | None
    run: Callable[[], AuditResult]
    description: str


def get_pit_specimens() -> list[AuditSpecimen]:
    """Return built-in Point-in-Time leakage specimens and valid UTC control."""
    from chronoguard.pit import audit_pit, audit_revisions

    def _future_available() -> AuditResult:
        df = pd.DataFrame(
            {
                "available_at": pd.to_datetime(
                    ["2025-01-01T00:00Z", "2025-01-05T00:00Z"], utc=True
                ),
                "decision_at": pd.to_datetime(
                    ["2025-01-02T00:00Z", "2025-01-03T00:00Z"], utc=True
                ),
            }
        )
        return audit_pit(df, name="pit_future_available")

    def _naive_datetime() -> AuditResult:
        df = pd.DataFrame(
            {
                "available_at": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                "decision_at": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            }
        )
        return audit_pit(df, name="pit_naive_datetime")

    def _restatement_leak() -> AuditResult:
        revisions = pd.DataFrame(
            {
                "entity_id": ["A", "A"],
                "period": ["2024Q4", "2024Q4"],
                "revision_id": [1, 2],
                "available_at": pd.to_datetime(
                    ["2025-01-10T00:00Z", "2025-02-15T00:00Z"], utc=True
                ),
                "value": [100.0, 120.0],
            }
        )
        leaky_snapshot = revisions.iloc[[1]].copy()
        return audit_revisions(
            revisions,
            as_of="2025-01-31T00:00Z",
            snapshot_df=leaky_snapshot,
            name="pit_restatement_leak",
        )

    def _valid_utc() -> AuditResult:
        df = pd.DataFrame(
            {
                "available_at": pd.to_datetime(
                    ["2025-01-01T00:00Z", "2025-01-02T12:00Z"], utc=True
                ),
                "decision_at": pd.to_datetime(
                    ["2025-01-01T00:00Z", "2025-01-03T00:00Z"], utc=True
                ),
            }
        )
        return audit_pit(df, name="pit_valid_utc")

    return [
        AuditSpecimen(
            name="pit_future_available",
            expected_status="failed",
            expected_code="pit_future_available",
            run=_future_available,
            description="available_at exceeds decision_at.",
        ),
        AuditSpecimen(
            name="pit_naive_datetime",
            expected_status="failed",
            expected_code="pit_naive_datetime",
            run=_naive_datetime,
            description="Timezone-naive datetime columns violate strict UTC contract.",
        ),
        AuditSpecimen(
            name="pit_restatement_leak",
            expected_status="failed",
            expected_code="pit_restatement_leak",
            run=_restatement_leak,
            description="Future revision leaked into an as_of snapshot.",
        ),
        AuditSpecimen(
            name="pit_valid_utc",
            expected_status="passed",
            expected_code=None,
            run=_valid_utc,
            description="Valid UTC-aware table with available_at <= decision_at.",
        ),
    ]


def get_cv_specimens() -> list[AuditSpecimen]:
    """Return built-in CV split leakage specimens and valid purged/embargoed control."""
    from chronoguard.cv import audit_splits

    def _overlap() -> AuditResult:
        splits: list[tuple[Any, Any]] = [(list(range(0, 12)), list(range(10, 20)))]
        return audit_splits(splits, name="cv_overlap")

    def _reversal() -> AuditResult:
        splits: list[tuple[Any, Any]] = [(list(range(15, 25)), list(range(5, 12)))]
        return audit_splits(splits, name="cv_time_reversal")

    def _purge_leak() -> AuditResult:
        splits: list[tuple[Any, Any]] = [(list(range(0, 10)), list(range(12, 20)))]
        return audit_splits(splits, horizon=5, name="cv_purge_leak")

    def _embargo_leak() -> AuditResult:
        splits: list[tuple[Any, Any]] = [
            (list(range(0, 8)) + list(range(16, 25)), list(range(8, 15)))
        ]
        return audit_splits(
            splits,
            embargo=3,
            allow_purged_future_train=True,
            name="cv_embargo_leak",
        )

    def _valid_purged_embargoed() -> AuditResult:
        splits: list[tuple[Any, Any]] = [
            (list(range(0, 8)) + list(range(22, 30)), list(range(12, 18)))
        ]
        return audit_splits(
            splits,
            horizon=3,
            embargo=3,
            allow_purged_future_train=True,
            name="cv_purged_embargoed",
        )

    return [
        AuditSpecimen(
            name="cv_overlap",
            expected_status="failed",
            expected_code="cv_overlap",
            run=_overlap,
            description="Train and validation indices overlap.",
        ),
        AuditSpecimen(
            name="cv_time_reversal",
            expected_status="failed",
            expected_code="cv_time_reversal",
            run=_reversal,
            description="Training indices appear after validation window.",
        ),
        AuditSpecimen(
            name="cv_purge_leak",
            expected_status="failed",
            expected_code="cv_purge_leak",
            run=_purge_leak,
            description="Training label horizon overlaps validation window.",
        ),
        AuditSpecimen(
            name="cv_embargo_leak",
            expected_status="failed",
            expected_code="cv_embargo_leak",
            run=_embargo_leak,
            description="Post-validation training sample violates embargo gap.",
        ),
        AuditSpecimen(
            name="cv_purged_embargoed",
            expected_status="passed",
            expected_code=None,
            run=_valid_purged_embargoed,
            description="Valid purged and embargoed CV split.",
        ),
    ]
