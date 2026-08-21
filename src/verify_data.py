

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

TRADING_DATE = "2012-06-21"
LEVELS = 10
TICKERS: List[str] = ["AAPL", "MSFT", "GOOG", "INTC", "AMZN"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA_DIR = PROJECT_ROOT / "data" / "lobster"

MESSAGE_COLUMNS = ["time", "event_type", "order_id", "size", "price", "direction"]

EVENT_TYPE_LABELS = {
    1: "new_limit_order",
    2: "partial_cancel",
    3: "full_cancel",
    4: "visible_execution",
    5: "hidden_execution",
    6: "cross_trade",
    7: "trading_halt",
}


def message_path(ticker: str) -> Path:
    return LOCAL_DATA_DIR / f"{ticker}_{TRADING_DATE}_34200000_57600000_message_{LEVELS}.csv"


def orderbook_path(ticker: str) -> Path:
    return LOCAL_DATA_DIR / f"{ticker}_{TRADING_DATE}_34200000_57600000_orderbook_{LEVELS}.csv"


def orderbook_columns(levels: int) -> List[str]:
    columns = []
    for level in range(1, levels + 1):
        columns.extend(
            [
                f"ask_price_{level}",
                f"ask_size_{level}",
                f"bid_price_{level}",
                f"bid_size_{level}",
            ]
        )
    return columns


def load_message_file(ticker: str) -> pd.DataFrame:
    
    return pd.read_csv(message_path(ticker), header=None, names=MESSAGE_COLUMNS)


def load_orderbook_file(ticker: str) -> pd.DataFrame:
    columns = orderbook_columns(LEVELS)
    return pd.read_csv(orderbook_path(ticker), header=None, names=columns)


def check_anomalies(ticker: str, messages: pd.DataFrame) -> List[str]:
    anomalies = []

    halts = int((messages["event_type"] == 7).sum())
    if halts > 0:
        anomalies.append(f"{halts} trading halt event(s) (event_type=7)")

    hidden = int((messages["event_type"] == 5).sum())
    if hidden > 0:
        anomalies.append(f"{hidden} hidden execution(s) (event_type=5)")

    negative_sizes = int((messages["size"] < 0).sum())
    if negative_sizes > 0:
        anomalies.append(f"{negative_sizes} row(s) with negative size")

    return anomalies


def summarize_ticker(ticker: str) -> dict:
    messages = load_message_file(ticker)
    orderbook = load_orderbook_file(ticker)

    assert len(messages) == len(orderbook), (
        f"{ticker}: message rows ({len(messages)}) != orderbook rows ({len(orderbook)})"
    )

    prices_dollars = messages["price"] / 10000.0
    event_counts = messages["event_type"].value_counts().sort_index()
    event_counts_labeled = {
        f"{event_type}:{EVENT_TYPE_LABELS.get(event_type, 'unknown')}": int(count)
        for event_type, count in event_counts.items()
    }

    anomalies = check_anomalies(ticker, messages)

    return {
        "ticker": ticker,
        "message_rows": len(messages),
        "orderbook_rows": len(orderbook),
        "event_type_counts": event_counts_labeled,
        "min_price_usd": float(prices_dollars.min()),
        "max_price_usd": float(prices_dollars.max()),
        "time_min_s": float(messages["time"].min()),
        "time_max_s": float(messages["time"].max()),
        "anomalies": anomalies,
    }


def print_summary_table(summaries: List[dict]) -> None:
    header = (
        f"{'ticker':7s} {'msg_rows':>10s} {'ob_rows':>10s} "
        f"{'min_$':>9s} {'max_$':>9s} {'time_range_s':>24s}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        time_range = f"{s['time_min_s']:.3f}-{s['time_max_s']:.3f}"
        print(
            f"{s['ticker']:7s} {s['message_rows']:10d} {s['orderbook_rows']:10d} "
            f"{s['min_price_usd']:9.2f} {s['max_price_usd']:9.2f} {time_range:>24s}"
        )
    print()

    for s in summaries:
        print(f"[{s['ticker']}] event_type counts: {s['event_type_counts']}")
    print()

    any_anomalies = False
    for s in summaries:
        if s["anomalies"]:
            any_anomalies = True
            for anomaly in s["anomalies"]:
                print(f"ANOMALY [{s['ticker']}]: {anomaly}")
    if not any_anomalies:
        print("No anomalies detected (no halts, no hidden executions, no negative sizes).")


def main() -> None:
    summaries = []
    for ticker in TICKERS:
        try:
            summaries.append(summarize_ticker(ticker))
        except FileNotFoundError as exc:
            print(f"[{ticker}] MISSING FILE: {exc}")
            raise
        except AssertionError as exc:
            print(f"[{ticker}] ASSERTION FAILED: {exc}")
            raise

    print_summary_table(summaries)


if __name__ == "__main__":
    main()
