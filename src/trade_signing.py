

from __future__ import annotations

import numpy as np
import pandas as pd

EXECUTION_EVENT_TYPES = (4, 5)


def sign_trades(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    is_trade = out["event_type"].isin(EXECUTION_EVENT_TYPES)

    trade_sign = np.where(is_trade.to_numpy(), -out["direction"].to_numpy(), 0)
    out["trade_sign"] = trade_sign.astype(np.int8)

    out["trade_size_signed"] = (
        out["trade_sign"].to_numpy().astype(np.int64) * out["size"].to_numpy().astype(np.int64)
    )

    return out
