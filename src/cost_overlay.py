
from __future__ import annotations

import pandas as pd


def estimate_tradeable_horizon(
    decay_df: pd.DataFrame, spread_bps_median: float, fee_bps: float = 0.5
) -> float:
    cost_bps = spread_bps_median + 2 * fee_bps
    cost_ret = cost_bps / 10000.0

    predicted_ret_mag = (decay_df["ic"] * decay_df["ret_std"]).abs()
    tradeable = decay_df.loc[predicted_ret_mag > cost_ret]
    if tradeable.empty:
        return float("inf")
    return float(tradeable["horizon_ns"].max())
