

from __future__ import annotations

from typing import Dict

import pandas as pd


def half_life_horizon_s(decay_df: pd.DataFrame, epsilon: float = 1e-3) -> float:
    d = decay_df.sort_values("horizon_ns")
    baseline = float(d["ic"].iloc[0])
    if abs(baseline) < epsilon:
        return float("nan")
    threshold = 0.5 * baseline
    hit = d[d["ic"] <= threshold] if baseline > 0 else d[d["ic"] >= threshold]
    if hit.empty:
        return float("inf")
    return float(hit["horizon_ns"].iloc[0] / 1e9)


def zero_crossing_horizon_s(decay_df: pd.DataFrame) -> float:
    d = decay_df.sort_values("horizon_ns")
    hit = d[(d["ci_lo"] <= 0) & (d["ci_hi"] >= 0)]
    if hit.empty:
        return float("inf")
    return float(hit["horizon_ns"].iloc[0] / 1e9)


def build_summary_row(
    ticker: str,
    decay_df: pd.DataFrame,
    tradeable_horizon_s: float,
    context: Dict[str, float],
) -> Dict[str, float]:
    return {
        "ticker": ticker,
        "half_life_s": half_life_horizon_s(decay_df),
        "zero_crossing_s": zero_crossing_horizon_s(decay_df),
        "tradeable_horizon_s": tradeable_horizon_s,
        "median_spread_bps": context["median_spread_bps"],
        "mean_trades_per_sec": context["trades_per_sec"],
        "hidden_vol_share_pct": context["hidden_share_of_volume"] * 100,
    }
