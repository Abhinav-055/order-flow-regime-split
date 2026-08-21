from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TICKER_ORDER = ["MSFT", "INTC", "AAPL", "GOOG", "AMZN"]
TICKER_COLORS = {
    "MSFT": "#1f77b4",  # cool -- small tick
    "INTC": "#17becf",  # cool -- small tick
    "AAPL": "#d62728",  # warm -- large tick
    "GOOG": "#ff7f0e",  # warm -- large tick
    "AMZN": "#e6ab02",  # warm -- large tick
}

LABEL_KIND_COLORS = {
    "mid": "#7f7f7f",
    "micro": "#1f77b4",
    "trade": "#2ca02c",
}


def _finalize(fig, ax, title: str, output_path: Path) -> None:
    ax.axhline(0, color="gray", linewidth=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("horizon (s, log scale)")
    ax.set_ylabel("Information Coefficient (Spearman)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_ic_decay(
    decay_df: pd.DataFrame,
    title: str,
    output_path: Path,
    annotation: Optional[str] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    if "ticker" in decay_df.columns:
        tickers_present = [t for t in TICKER_ORDER if t in set(decay_df["ticker"])]
        for ticker in tickers_present:
            sub = decay_df[decay_df["ticker"] == ticker].sort_values("horizon_ns")
            color = TICKER_COLORS.get(ticker)
            x = sub["horizon_ns"] / 1e9
            n_last = sub["n_eff"].iloc[-1]
            ax.plot(x, sub["ic"], marker="o", color=color, label=f"{ticker} (n={n_last / 1000:.0f}k)")
            ax.fill_between(x, sub["ci_lo"], sub["ci_hi"], color=color, alpha=0.15)
    else:
        sub = decay_df.sort_values("horizon_ns")
        x = sub["horizon_ns"] / 1e9
        n_last = sub["n_eff"].iloc[-1]
        ax.plot(x, sub["ic"], marker="o", color="#1f77b4", label=f"n={n_last / 1000:.0f}k")
        ax.fill_between(x, sub["ci_lo"], sub["ci_hi"], color="#1f77b4", alpha=0.15)

    if annotation:
        ax.text(
            0.02,
            0.02,
            annotation,
            transform=ax.transAxes,
            fontsize=8,
            va="bottom",
            ha="left",
            style="italic",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
        )

    _finalize(fig, ax, title, output_path)


def plot_label_comparison(
    decay_dfs: Dict[str, pd.DataFrame],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for kind in ("mid", "micro", "trade"):
        if kind not in decay_dfs:
            continue
        sub = decay_dfs[kind].sort_values("horizon_ns")
        x = sub["horizon_ns"] / 1e9
        n_last = sub["n_eff"].iloc[-1]
        color = LABEL_KIND_COLORS[kind]
        ax.plot(x, sub["ic"], marker="o", color=color, label=f"ret_{kind} (n={n_last / 1000:.0f}k)")
        ax.fill_between(x, sub["ci_lo"], sub["ci_hi"], color=color, alpha=0.15)

    _finalize(fig, ax, title, output_path)
