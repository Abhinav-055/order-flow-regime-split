from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from features import micro_price

# 100ms, 250ms, 500ms, 1s, 2s, 5s, 10s, 30s, 60s, in nanoseconds.
DEFAULT_HORIZONS_NS: List[int] = [
    100_000_000,
    250_000_000,
    500_000_000,
    1_000_000_000,
    2_000_000_000,
    5_000_000_000,
    10_000_000_000,
    30_000_000_000,
    60_000_000_000,
]

MIN_TRADE_WINDOW_TAIL_NS = 1_000_000_000  # floor on the ret_trade search window


def _trade_window_tail_ns(horizon_ns: int) -> int:
    return max(int(0.5 * horizon_ns) + 500_000_000, MIN_TRADE_WINDOW_TAIL_NS)


def _format_horizon(horizon_ns: int) -> str:
    if horizon_ns < 1_000_000_000:
        return f"{horizon_ns // 1_000_000}ms"
    return f"{horizon_ns // 1_000_000_000}s"


def compute_forward_returns(df: pd.DataFrame, horizons_ns: List[int]) -> pd.DataFrame:
    if not df["time_ns"].is_monotonic_increasing:
        raise ValueError("df must be sorted ascending by time_ns for merge_asof-based labeling")

    if "micro_price" not in df.columns:
        micro = micro_price(df)
    else:
        micro = df["micro_price"]

    book_ref = pd.DataFrame(
        {
            "time_ns": df["time_ns"].to_numpy(),
            "mid_price": df["mid_price"].to_numpy(),
            "micro_price": micro.to_numpy(),
        }
    )

    is_trade = df["event_type"].isin([4, 5]).to_numpy()
    trades_ref = pd.DataFrame(
        {
            "trade_time_ns": df["time_ns"].to_numpy()[is_trade],
            "trade_price": df["price_dollars"].to_numpy()[is_trade],
        }
    )

    mid_t = df["mid_price"].to_numpy()
    micro_t = micro.to_numpy()
    time_ns_t = df["time_ns"].to_numpy()

    out: Dict[str, np.ndarray] = {"time_ns": time_ns_t}

    for horizon_ns in horizons_ns:
        label = _format_horizon(horizon_ns)
        target = pd.DataFrame({"target_time": time_ns_t + horizon_ns})

        book_matched = pd.merge_asof(
            target,
            book_ref,
            left_on="target_time",
            right_on="time_ns",
            direction="backward",
            allow_exact_matches=False,
        )
        mid_future = book_matched["mid_price"].to_numpy()
        micro_future = book_matched["micro_price"].to_numpy()

        out[f"ret_mid_{label}"] = (mid_future - mid_t) / mid_t
        out[f"ret_micro_{label}"] = (micro_future - micro_t) / micro_t

        trade_matched = pd.merge_asof(
            target,
            trades_ref,
            left_on="target_time",
            right_on="trade_time_ns",
            direction="forward",
            allow_exact_matches=True,
        )
        trade_time = trade_matched["trade_time_ns"].to_numpy()
        trade_price = trade_matched["trade_price"].to_numpy()
        tail_ns = _trade_window_tail_ns(horizon_ns)
        within_window = trade_time <= (target["target_time"].to_numpy() + tail_ns)
        # trade_time is NaN where no future trade exists at all; comparisons
        # against NaN are False, so within_window is already False there.
        trade_price_windowed = np.where(within_window, trade_price, np.nan)

        out[f"ret_trade_{label}"] = np.log(trade_price_windowed / mid_t)

    return pd.DataFrame(out, index=df.index)


def report_label_coverage(labels_df: pd.DataFrame, horizons_ns: List[int]) -> pd.DataFrame:
    total = len(labels_df)
    rows = []
    for horizon_ns in horizons_ns:
        label = _format_horizon(horizon_ns)
        for kind in ("mid", "micro", "trade"):
            col = f"ret_{kind}_{label}"
            n_valid = int(labels_df[col].notna().sum())
            rows.append(
                {
                    "horizon": label,
                    "horizon_ns": horizon_ns,
                    "label": kind,
                    "n_total": total,
                    "n_valid": n_valid,
                    "frac_valid": n_valid / total if total else float("nan"),
                }
            )
    coverage = pd.DataFrame(rows)
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(coverage.to_string(index=False))
    return coverage
