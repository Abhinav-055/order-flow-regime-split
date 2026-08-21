

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

DEFAULT_DELTA_T_NS = 100_000_000  # 100ms


def _time_since_last_trade_ns(df: pd.DataFrame) -> np.ndarray:
    time_ns = df["time_ns"].to_numpy()
    is_trade = df["event_type"].isin([4, 5]).to_numpy()
    last_trade_time = np.where(is_trade, time_ns, np.nan)
    last_trade_time = pd.Series(last_trade_time).ffill().to_numpy()
    return time_ns - last_trade_time


def _last_trade_sign(df: pd.DataFrame) -> np.ndarray:
    is_trade = df["event_type"].isin([4, 5]).to_numpy()
    last_sign = np.where(is_trade, df["trade_sign"].to_numpy(), np.nan)
    return pd.Series(last_sign).ffill().to_numpy()


def split_post_trade_vs_quiescent(
    df: pd.DataFrame, delta_t_ns: int = DEFAULT_DELTA_T_NS
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    since = _time_since_last_trade_ns(df)
    is_post = since <= delta_t_ns  # NaN (pre-first-trade) evaluates False -> quiescent
    return df.loc[is_post].copy(), df.loc[~is_post].copy()


def split_same_vs_opposite_side_flow(
    df: pd.DataFrame, feature_col: str, delta_t_ns: int = DEFAULT_DELTA_T_NS
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    since = _time_since_last_trade_ns(df)
    is_post = since <= delta_t_ns
    post = df.loc[is_post].copy()

    last_sign = _last_trade_sign(df)[is_post]
    feature_sign = np.sign(post[feature_col].to_numpy())

    same = feature_sign == last_sign
    opposite = feature_sign == -last_sign
    return post.loc[same].copy(), post.loc[opposite].copy()
