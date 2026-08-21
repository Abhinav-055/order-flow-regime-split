

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from trade_signing import sign_trades

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def run_sanity_checks(df: pd.DataFrame, ticker: str) -> Dict[str, float]:
    if "trade_sign" not in df.columns:
        df = sign_trades(df)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Sanity checks: {ticker} ===")

    event_counts = df["event_type"].value_counts().sort_index()
    print("\nEvent type counts:")
    print(event_counts.to_string())

    n_halts = int((df["event_type"] == 7).sum())
    n_hidden = int((df["event_type"] == 5).sum())
    price_cols = [c for c in df.columns if c.startswith("bid_px_") or c.startswith("ask_px_")]
    n_sentinel_rows = int(df[price_cols].isna().any(axis=1).sum())

    print(f"\nHalts (event_type=7): {n_halts}")
    print(f"Hidden executions (event_type=5): {n_hidden}")
    print(
        f"Rows with >=1 empty/sentinel book level (NaN price after conversion): "
        f"{n_sentinel_rows:,} ({n_sentinel_rows / len(df):.4%} of rows)"
    )

    crossed = df["bid_px_1"] >= df["ask_px_1"]
    n_crossed = int(crossed.sum())
    print(
        f"\nCrossed/locked book states (bid_px_1 >= ask_px_1): {n_crossed} "
        f"({n_crossed / len(df):.4%} of rows) -- should be ~0"
    )

    spread_bps = df["spread_bps"].dropna()
    print(
        f"\nSpread (bps): min={spread_bps.min():.3f}  "
        f"median={spread_bps.median():.3f}  max={spread_bps.max():.3f}"
    )

    n_messages = len(df)
    is_trade = df["event_type"].isin([4, 5])
    n_trades = int(is_trade.sum())
    gross_traded_volume = int(df.loc[is_trade, "size"].sum())
    total_signed_volume = int(df["trade_size_signed"].sum())

    print(f"\nTotal messages: {n_messages:,}")
    print(f"Total trades (visible + hidden executions): {n_trades:,}")
    print(f"Gross traded volume (shares): {gross_traded_volume:,}")
    print(f"Net signed volume (buy - sell, shares): {total_signed_volume:,}")

    hidden_volume = int(df.loc[df["event_type"] == 5, "size"].sum())
    hidden_share = hidden_volume / gross_traded_volume if gross_traded_volume else float("nan")
    print(
        f"\nHidden execution volume: {hidden_volume:,} shares "
        f"({hidden_share:.2%} of total executed volume)"
    )

    time_span_sec = df["time_sec"].max() - df["time_sec"].min()
    trades_per_sec = n_trades / time_span_sec if time_span_sec else float("nan")
    mean_price = float(df["mid_price"].mean())
    mean_depth_l1 = float((df["bid_sz_1"] + df["ask_sz_1"]).mean())
    mean_spread_bps = float(spread_bps.mean())
    median_spread_bps = float(spread_bps.median())

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["time_sec"] / 3600, df["mid_price"], linewidth=0.5)
    ax.set_xlabel("Time (hour of day)")
    ax.set_ylabel("Mid price ($)")
    ax.set_title(f"{ticker} mid-price, {2012}-06-21")
    fig.tight_layout()
    mid_path = FIGURES_DIR / f"{ticker}_mid.png"
    fig.savefig(mid_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(spread_bps, bins=100)
    ax.set_xlabel("Spread (bps)")
    ax.set_ylabel("Count")
    ax.set_title(f"{ticker} spread distribution")
    fig.tight_layout()
    spread_path = FIGURES_DIR / f"{ticker}_spread.png"
    fig.savefig(spread_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {mid_path}")
    print(f"Saved: {spread_path}")

    return {
        "ticker": ticker,
        "n_messages": n_messages,
        "mean_spread_bps": mean_spread_bps,
        "median_spread_bps": median_spread_bps,
        "mean_price": mean_price,
        "trades_per_sec": trades_per_sec,
        "mean_depth_l1": mean_depth_l1,
        "hidden_share_of_volume": hidden_share,
        "n_crossed": n_crossed,
    }
