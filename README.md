# ChronoGuard

[![CI](https://github.com/kias7410/chronoguard/actions/workflows/ci.yml/badge.svg)](https://github.com/kias7410/chronoguard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Generic time-series leakage and overfitting audit framework for Python and `pytest`.

Detects four classes of silent failure across `pandas`, `numpy`, `scikit-learn`, LightGBM, and PyTorch pipelines:

1. **Causal Prefix & Perturbation Audit (Pillar 1):** Future perturbation (`extreme`, `noise`, `sign_flip`, `nan`), prefix truncation, and root-cause attribution (culprit columns + `max_leak_lag`).
2. **Point-in-Time (PIT) & Revision Contract Audit (Pillar 2):** Strict UTC-normalized `available_at <= decision_at` checks, naive-datetime policy, and deterministic `as_of` revision reconstruction with SHA-256 hash verification.
3. **Purged / Embargoed CV & Split Audit (Pillar 3):** Overlap, time-reversal, `t1`/`horizon` purge leaks, embargo leaks, and `fit-before-split` sensitivity checks.
4. **Statistical Overfitting Audit (Pillar 4, optional extra `[stats]`):** Deflated Sharpe Ratio (DSR), CSCV Probability of Backtest Overfitting (PBO), and cost-multiplier sensitivity gates.

## Installation

Core (`numpy` + `pandas` only):

```powershell
uv pip install -e .
```

With optional extras:

```powershell
uv pip install -e ".[pytest,stats,sklearn]"
```

## 5-Minute Quickstart

### 1. Future Leakage Test (Pillar 1)

```python
import pandas as pd
from chronoguard import assert_causal

def bad_feature(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": df["a"].shift(-1)}, index=df.index)

assert_causal(bad_feature, df)
# Raises AssertionError with t_cut, culprit_columns=['a'], max_leak_lag=1

# For transforms that strictly reject NaN inputs (e.g., sklearn PCA / scipy solvers):
from chronoguard import FINITE_PERTURBATIONS
assert_causal(finite_only_transform, df, perturbations=FINITE_PERTURBATIONS)
```

### 2. PIT & Revision Snapshot Verification (Pillar 2)

```python
from chronoguard import assert_pit_valid, reconstruct_as_of, audit_revisions

assert_pit_valid(events_df, available_col="available_at", decision_col="decision_at")
snap_df, sha256_hash = reconstruct_as_of(revisions_df, as_of="2025-01-31T00:00Z")
audit_revisions(revisions_df, as_of="2025-01-31T00:00Z", snapshot_df=snap_df)
```

### 3. Purged / Embargoed CV Audit (Pillar 3)

```python
from chronoguard import assert_splits_purged, audit_pipeline_fit

assert_splits_purged(splits, timestamps=idx, t1=label_end_times, embargo=pd.Timedelta(days=2))
audit_pipeline_fit(pipeline, X)
```

### 4. DSR / PBO / Cost Sensitivity (Pillar 4)

```python
from chronoguard.stats import audit_trials, deflated_sharpe_ratio, probability_of_backtest_overfitting

dsr = deflated_sharpe_ratio(best_returns, n_trials=20)
pbo = probability_of_backtest_overfitting(returns_matrix, n_partitions=8)
result = audit_trials("trials.csv", selected_returns=best_returns, returns_matrix=returns_matrix)
```

### 5. `pytest` Plugin & Reports

The `pytest11` entry point registers the `chronoguard` marker and fixtures (`causal_auditor`, `pit_auditor`, `cv_auditor`, `chronoguard_report_sink`).

```python
import pytest

@pytest.mark.chronoguard
def test_features_are_causal(causal_auditor, df):
    causal_auditor(build_features, df)
```

Render audit results as Markdown or JSON:

```python
from chronoguard import render_summary_table, results_to_json, to_markdown
```

## Run Leak Zoo & Quality Gates

```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check src tests examples
.venv\Scripts\mypy.exe src tests
```

Run the quickstart demo:

```powershell
.venv\Scripts\python.exe examples\quickstart.py
```

## License

[MIT](LICENSE)

## Disclaimer

ChronoGuard is provided "as is", without warranty of any kind, under the MIT License. Passing an audit (`PASSED`) does not guarantee the complete absence of lookahead leakage, overfitting, or other defects in your data, features, models, or backtests. Nothing in this repository constitutes financial or investment advice; use in production or trading workflows is solely at your own risk.
