from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import polars as pl

TRADING_DATE = "2012-06-21"
LEVELS = 10

SENTINEL_PRICE = 9_999_999_999

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA_DIR = PROJECT_ROOT / "data" / "lobster"

MESSAGE_COLUMNS = ["time", "event_type", "order_id", "size", "price", "direction"]


def _orderbook_raw_columns(levels: int) -> List[str]:
    columns = []
    for level in range(1, levels + 1):
        columns.extend(
            [f"ask_px_{level}", f"ask_sz_{level}", f"bid_px_{level}", f"bid_sz_{level}"]
        )
    return columns


class LOBSTERLoader:
    def __init__(
        self,
        data_dir: Path = LOCAL_DATA_DIR,
        trading_date: str = TRADING_DATE,
        levels: int = LEVELS,
    ) -> None:
        self.data_dir = data_dir
        self.trading_date = trading_date
        self.levels = levels

    def _message_path(self, ticker: str) -> Path:
        return self.data_dir / (
            f"{ticker}_{self.trading_date}_34200000_57600000_message_{self.levels}.csv"
        )

    def _orderbook_path(self, ticker: str) -> Path:
        return self.data_dir / (
            f"{ticker}_{self.trading_date}_34200000_57600000_orderbook_{self.levels}.csv"
        )

    def load_ticker(self, ticker: str) -> pd.DataFrame:
        
        msg_path = self._message_path(ticker)
        ob_path = self._orderbook_path(ticker)
        if not msg_path.exists():
            raise FileNotFoundError(f"{ticker}: message file not found at {msg_path}")
        if not ob_path.exists():
            raise FileNotFoundError(f"{ticker}: orderbook file not found at {ob_path}")

        msg = pl.read_csv(msg_path, has_header=False, new_columns=MESSAGE_COLUMNS)
        raw_ob_cols = _orderbook_raw_columns(self.levels)
        ob = pl.read_csv(ob_path, has_header=False, new_columns=raw_ob_cols)

        if msg.height != ob.height:
            raise ValueError(
                f"{ticker}: message rows ({msg.height}) != orderbook rows "
                f"({ob.height}); row k of each file must align 1:1, so this "
                "pair cannot be safely reconstructed."
            )

        msg = self._prepare_messages(msg)
        ob = self._prepare_orderbook(ob)

        combined = pl.concat([msg, ob], how="horizontal")
        combined = self._add_book_summary_columns(combined)

        return combined.to_pandas()

    @staticmethod
    def _prepare_messages(msg: pl.DataFrame) -> pl.DataFrame:
        msg = msg.with_columns(
            [
                pl.col("time").cast(pl.Float64).alias("time_sec"),
                (pl.col("price") / 10000.0).cast(pl.Float64).alias("price_dollars"),
                pl.col("event_type").cast(pl.Int8),
                pl.col("order_id").cast(pl.Int64),
                pl.col("size").cast(pl.Int32),
                pl.col("direction").cast(pl.Int8),
            ]
        )
        msg = msg.with_columns(
            (pl.col("time_sec") * 1_000_000).round(0).cast(pl.Int64).alias("_time_us")
        )
        msg = msg.with_columns((pl.col("_time_us") * 1000).alias("time_ns"))

        return msg.select(
            ["time_sec", "time_ns", "event_type", "order_id", "size", "price_dollars", "direction"]
        )

    def _prepare_orderbook(self, ob: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        for level in range(1, self.levels + 1):
            bid_px, bid_sz = f"bid_px_{level}", f"bid_sz_{level}"
            ask_px, ask_sz = f"ask_px_{level}", f"ask_sz_{level}"
            exprs.append(
                pl.when(pl.col(bid_px).abs() == SENTINEL_PRICE)
                .then(None)
                .otherwise(pl.col(bid_px) / 10000.0)
                .cast(pl.Float64)
                .alias(bid_px)
            )
            exprs.append(pl.col(bid_sz).cast(pl.Int32).alias(bid_sz))
            exprs.append(
                pl.when(pl.col(ask_px).abs() == SENTINEL_PRICE)
                .then(None)
                .otherwise(pl.col(ask_px) / 10000.0)
                .cast(pl.Float64)
                .alias(ask_px)
            )
            exprs.append(pl.col(ask_sz).cast(pl.Int32).alias(ask_sz))
        ob = ob.with_columns(exprs)

        bid_px_cols = [f"bid_px_{l}" for l in range(1, self.levels + 1)]
        bid_sz_cols = [f"bid_sz_{l}" for l in range(1, self.levels + 1)]
        ask_px_cols = [f"ask_px_{l}" for l in range(1, self.levels + 1)]
        ask_sz_cols = [f"ask_sz_{l}" for l in range(1, self.levels + 1)]
        return ob.select(bid_px_cols + bid_sz_cols + ask_px_cols + ask_sz_cols)

    @staticmethod
    def _add_book_summary_columns(combined: pl.DataFrame) -> pl.DataFrame:
        combined = combined.with_columns(
            ((pl.col("bid_px_1") + pl.col("ask_px_1")) / 2).alias("mid_price")
        )
        combined = combined.with_columns(
            (pl.col("ask_px_1") - pl.col("bid_px_1")).alias("spread")
        )
        combined = combined.with_columns(
            (pl.col("spread") / pl.col("mid_price") * 10000).alias("spread_bps")
        )
        return combined
