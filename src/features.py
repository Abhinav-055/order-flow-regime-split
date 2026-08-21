

from __future__ import annotations

import numpy as np
import pandas as pd


def queue_imbalance_l1(df: pd.DataFrame) -> pd.Series:
    bid_sz = df["bid_sz_1"].to_numpy(dtype=np.float64)
    ask_sz = df["ask_sz_1"].to_numpy(dtype=np.float64)
    denom = bid_sz + ask_sz
    imbalance = np.where(denom > 0, (bid_sz - ask_sz) / denom, np.nan)
    return pd.Series(imbalance, index=df.index, name="queue_imbalance_l1")


def queue_imbalance_multilevel(
    df: pd.DataFrame, decay: float = 0.5, n_levels: int = 5
) -> pd.Series:
    weights = decay ** np.arange(n_levels)
    bid_cols = [f"bid_sz_{k}" for k in range(1, n_levels + 1)]
    ask_cols = [f"ask_sz_{k}" for k in range(1, n_levels + 1)]
    weighted_bid = (df[bid_cols].to_numpy(dtype=np.float64) * weights).sum(axis=1)
    weighted_ask = (df[ask_cols].to_numpy(dtype=np.float64) * weights).sum(axis=1)
    denom = weighted_bid + weighted_ask
    imbalance = np.where(denom > 0, (weighted_bid - weighted_ask) / denom, np.nan)
    return pd.Series(
        imbalance, index=df.index, name=f"queue_imbalance_ml_{n_levels}lv_{decay:g}"
    )


def micro_price(df: pd.DataFrame) -> pd.Series:
    bid_px = df["bid_px_1"].to_numpy(dtype=np.float64)
    ask_px = df["ask_px_1"].to_numpy(dtype=np.float64)
    bid_sz = df["bid_sz_1"].to_numpy(dtype=np.float64)
    ask_sz = df["ask_sz_1"].to_numpy(dtype=np.float64)
    denom = bid_sz + ask_sz
    micro = np.where(
        denom > 0, (ask_sz * bid_px + bid_sz * ask_px) / denom, (bid_px + ask_px) / 2
    )
    return pd.Series(micro, index=df.index, name="micro_price")


def micro_minus_mid_bps(df: pd.DataFrame) -> pd.Series:
    micro = df["micro_price"] if "micro_price" in df.columns else micro_price(df)
    diff_bps = (micro.to_numpy() - df["mid_price"].to_numpy()) / df["mid_price"].to_numpy() * 10000
    return pd.Series(diff_bps, index=df.index, name="micro_minus_mid_bps")


def ofi(df: pd.DataFrame, window_events: int = 100, window_sec: float = 1.0) -> pd.DataFrame:
    bid_px = df["bid_px_1"].to_numpy(dtype=np.float64)
    ask_px = df["ask_px_1"].to_numpy(dtype=np.float64)
    bid_sz = df["bid_sz_1"].to_numpy(dtype=np.float64)
    ask_sz = df["ask_sz_1"].to_numpy(dtype=np.float64)

    d_bid_px = np.diff(bid_px, prepend=np.nan)
    d_ask_px = np.diff(ask_px, prepend=np.nan)
    bid_sz_prev = np.concatenate([[np.nan], bid_sz[:-1]])
    ask_sz_prev = np.concatenate([[np.nan], ask_sz[:-1]])

    bid_contrib = np.where(
        d_bid_px > 0, bid_sz, np.where(d_bid_px == 0, bid_sz - bid_sz_prev, -bid_sz_prev)
    )
    ask_contrib = np.where(
        d_ask_px < 0, ask_sz, np.where(d_ask_px == 0, ask_sz - ask_sz_prev, -ask_sz_prev)
    )
    e = bid_contrib - ask_contrib
    e[0] = 0.0  # first row of the day has no prior state to diff against

    e_series = pd.Series(e, index=df.index)
    event_col = f"ofi_{window_events}ev"
    ofi_event = e_series.rolling(window=window_events, min_periods=window_events).sum()

    time_dt = pd.to_datetime(df["time_ns"].to_numpy(), unit="ns")
    e_by_time = pd.Series(e, index=time_dt)
    ofi_time_raw = e_by_time.rolling(pd.Timedelta(seconds=window_sec), min_periods=1).sum()
    elapsed = df["time_sec"].to_numpy() - df["time_sec"].to_numpy()[0]
    time_col = f"ofi_{window_sec:g}s"
    ofi_time = pd.Series(
        np.where(elapsed >= window_sec, ofi_time_raw.to_numpy(), np.nan),
        index=df.index,
    )

    return pd.DataFrame({event_col: ofi_event, time_col: ofi_time}, index=df.index)


def trade_sign_imbalance(df: pd.DataFrame, window_sec: float = 10.0) -> pd.Series:
    is_trade = df["event_type"].isin([4, 5]).to_numpy()
    signed = df["trade_size_signed"].to_numpy(dtype=np.float64)
    gross = np.where(is_trade, df["size"].to_numpy(dtype=np.float64), 0.0)

    time_dt = pd.to_datetime(df["time_ns"].to_numpy(), unit="ns")
    signed_roll = pd.Series(signed, index=time_dt).rolling(pd.Timedelta(seconds=window_sec)).sum()
    gross_roll = pd.Series(gross, index=time_dt).rolling(pd.Timedelta(seconds=window_sec)).sum()

    gross_np = gross_roll.to_numpy()
    imbalance = np.full_like(gross_np, np.nan)
    np.divide(signed_roll.to_numpy(), gross_np, out=imbalance, where=gross_np > 0)
    return pd.Series(
        imbalance, index=df.index, name=f"trade_sign_imbalance_{window_sec:g}s"
    )


def trade_sign_autocorr(df: pd.DataFrame, lag: int = 1, window_trades: int = 500) -> pd.Series:
    is_trade = df["event_type"].isin([4, 5])
    trade_signs = df.loc[is_trade, "trade_sign"].astype(np.float64)
    shifted = trade_signs.shift(lag)
    rolling_corr = trade_signs.rolling(window_trades).corr(shifted)

    out = pd.Series(np.nan, index=df.index, name=f"trade_sign_autocorr_lag{lag}")
    out.loc[is_trade] = rolling_corr.to_numpy()
    return out
