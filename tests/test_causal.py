"""Unit tests for chronoguard Pillar 1 causal audit."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from chronoguard import FINITE_PERTURBATIONS, assert_causal, audit_causal


def test_assert_causal_passes_on_numpy_lag() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 2))

    def lag_one(arr: np.ndarray) -> np.ndarray:
        out = np.full_like(arr, np.nan, dtype=np.float64)
        out[1:] = arr[:-1]
        return out

    result = assert_causal(lag_one, x)
    assert result.passed
    assert result.findings == ()


def test_assert_causal_raises_with_attribution_on_numpy_leak() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 3))

    def leak_col_two(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:-1, 2] = arr[1:, 2]
        return out

    with pytest.raises(AssertionError) as exc_info:
        assert_causal(leak_col_two, x, cutoffs=(20,))

    msg = str(exc_info.value)
    assert "future_perturbation_leak" in msg
    assert "culprit_columns=[2]" in msg
    assert "max_leak_lag=1" in msg


def test_audit_causal_skips_when_insufficient_rows() -> None:
    df = pd.DataFrame({"a": [1.0]})
    result = audit_causal(lambda d: d, df)
    assert result.status == "skipped"
    assert result.findings[0].code == "insufficient_rows"


def test_audit_causal_skips_when_no_numeric_columns() -> None:
    df = pd.DataFrame({"label": ["a", "b", "c", "d"]})
    result = audit_causal(lambda d: d, df)
    assert result.status == "skipped"
    assert result.findings[0].code == "no_numeric_columns"


def test_audit_causal_fails_on_output_length_mismatch() -> None:
    df = pd.DataFrame({"a": np.arange(10, dtype=np.float64)})
    result = audit_causal(lambda d: d.iloc[1:], df)
    assert result.status == "failed"
    assert result.findings[0].code == "output_length_mismatch"


def test_audit_causal_does_not_mutate_input() -> None:
    df = pd.DataFrame({"a": np.arange(30, dtype=np.float64), "b": np.ones(30, dtype=np.float64)})
    original = df.copy(deep=True)
    result = audit_causal(lambda d: d.shift(1), df)
    assert result.passed
    pd.testing.assert_frame_equal(df, original)


def test_audit_causal_result_json_roundtrip() -> None:
    df = pd.DataFrame({"a": np.arange(20, dtype=np.float64)})
    result = audit_causal(lambda d: d.shift(-1), df, cutoffs=(10,))
    payload = json.loads(result.to_json())
    assert payload["status"] == "failed"
    assert payload["findings"][0]["code"] == "future_perturbation_leak"
    assert payload["findings"][0]["attribution"]["max_leak_lag"] == 1


def test_audit_causal_tolerance_allows_tiny_numerical_noise() -> None:
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=30)})

    def jitter(d: pd.DataFrame) -> pd.DataFrame:
        # Tiny deterministic perturbation dependent on the future sum.
        eps = 1e-12 * float(np.sign(d["a"].iloc[-1]))
        return pd.DataFrame({"y": d["a"].shift(1) + eps}, index=d.index)

    strict = audit_causal(
        jitter,
        df,
        cutoffs=(15,),
        perturbations=("extreme", "noise", "sign_flip"),
        atol=0.0,
        rtol=0.0,
    )
    assert strict.status == "failed"

    relaxed = audit_causal(
        jitter,
        df,
        cutoffs=(15,),
        perturbations=("extreme", "noise", "sign_flip"),
        atol=1e-9,
        rtol=0.0,
    )
    assert relaxed.status == "passed"


def test_finite_only_transform_nan_hint_and_preset() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 2))

    def finite_only_lag(arr: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input X contains NaN")
        out = np.zeros_like(arr, dtype=np.float64)
        out[1:] = arr[:-1]
        return out

    with pytest.raises(ValueError, match="FINITE_PERTURBATIONS"):
        audit_causal(finite_only_lag, x, cutoffs=(15,))

    res = assert_causal(
        finite_only_lag,
        x,
        cutoffs=(15,),
        perturbations=FINITE_PERTURBATIONS,
    )
    assert res.passed
