"""Quickstart example demonstrating all four pillars of chronoguard."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chronoguard import (
    audit_causal,
    audit_pit,
    audit_splits,
    render_summary_table,
    to_markdown,
)
from chronoguard.stats import audit_trials


def main() -> None:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2025-01-01", periods=60, freq="D", tz="UTC")
    df = pd.DataFrame({"price": np.cumsum(rng.normal(0, 1, 60)) + 100.0}, index=idx)

    # Pillar 1: Causal prefix & perturbation audit
    causal_leak = audit_causal(
        lambda d: pd.DataFrame({"feat": d["price"].shift(-1)}, index=d.index),
        df,
        name="feature_shift_minus_1",
    )

    # Pillar 2: Point-in-Time UTC contract audit
    pit_df = pd.DataFrame(
        {
            "available_at": pd.to_datetime(["2025-01-01T00:00Z", "2025-01-02T00:00Z"], utc=True),
            "decision_at": pd.to_datetime(["2025-01-01T06:00Z", "2025-01-03T00:00Z"], utc=True),
        }
    )
    pit_res = audit_pit(pit_df, name="pit_contract")

    # Pillar 3: Purged / embargoed CV split audit
    splits = [(list(range(0, 20)), list(range(25, 40)))]
    cv_res = audit_splits(splits, horizon=3, embargo=2, name="cv_purged")

    # Pillar 4: DSR / PBO / cost sensitivity audit
    returns_mat = rng.normal(loc=0.0, scale=0.01, size=(120, 8))
    ledger = pd.DataFrame(
        {
            "trial_id": [f"t{i}" for i in range(8)],
            "gross_return": [0.0005] * 8,
            "cost": [0.0004] * 8,
        }
    )
    stats_res = audit_trials(
        ledger,
        selected_returns=returns_mat[:, 0],
        returns_matrix=returns_mat,
        name="stats_gate",
    )

    print(render_summary_table([causal_leak, pit_res, cv_res, stats_res]))
    print()
    print(to_markdown(causal_leak))


if __name__ == "__main__":
    main()
