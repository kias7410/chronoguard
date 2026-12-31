"""Template adapter showing how to wire chronoguard into a regimemesh-oss pipeline.

NOTE: Sibling repository paths are outside this sandbox, so this example uses a
generic regime-inference callable contract. Replace the mock function below with
your actual RegimeMesh state estimator / transition score transform.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from chronoguard import audit_causal, audit_pit, audit_splits, render_summary_table


def regimemesh_infer_example(obs_df: pd.DataFrame) -> pd.DataFrame:
    """Example causal regime scoring (expanding z-score + smoothed state proxy)."""
    x = obs_df["spread"]
    mean = x.expanding(min_periods=5).mean()
    std = x.expanding(min_periods=5).std(ddof=0).replace(0.0, np.nan)
    z = (x - mean) / std
    # Forward-looking smoothing would fail causal audit; ewm(adjust=False) is strictly causal.
    score = z.ewm(span=5, adjust=False).mean().shift(1)
    return pd.DataFrame({"regime_score": score}, index=obs_df.index)


def main() -> None:
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-01-01", periods=100, freq="D", tz="UTC")
    obs_df = pd.DataFrame(
        {
            "spread": np.cumsum(rng.normal(0.0, 0.2, size=len(idx))),
            "vol": np.abs(rng.normal(1.0, 0.2, size=len(idx))),
        },
        index=idx,
    )

    # 1. Verify regime inference never uses future observations (e.g., Viterbi full smoothing)
    causal_res = audit_causal(
        regimemesh_infer_example,
        obs_df,
        cutoffs=(25, 50, 75),
        name="regimemesh:causal_inference",
    )

    # 2. Verify regime event timestamps obey strict UTC Point-in-Time contract
    events = pd.DataFrame(
        {
            "available_at": idx[:5],
            "decision_at": idx[:5] + pd.Timedelta(hours=1),
        }
    )
    pit_res = audit_pit(events, name="regimemesh:event_pit")

    # 3. Verify walk-forward regime validation splits have no overlap or purge leak
    splits = [
        (list(range(0, 40)), list(range(45, 65))),
        (list(range(0, 60)), list(range(65, 85))),
    ]
    cv_res = audit_splits(
        splits,
        timestamps=idx,
        horizon=pd.Timedelta(days=3),
        name="regimemesh:cv",
    )

    print(render_summary_table([causal_res, pit_res, cv_res]))


if __name__ == "__main__":
    main()
