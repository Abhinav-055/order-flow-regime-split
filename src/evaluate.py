from __future__ import annotations

from typing import List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from labels import _format_horizon

Z_95 = 1.959963984540054  # two-sided 95% normal critical value


def _aligned_ranks(feature: pd.Series, forward_return: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    mask = feature.notna() & forward_return.notna()
    f = feature[mask].to_numpy(dtype=np.float64)
    r = forward_return[mask].to_numpy(dtype=np.float64)
    rank_f = pd.Series(f).rank().to_numpy()
    rank_r = pd.Series(r).rank().to_numpy()
    return rank_f, rank_r


def information_coefficient(feature: pd.Series, forward_return: pd.Series) -> float:
    rank_f, rank_r = _aligned_ranks(feature, forward_return)
    if len(rank_f) < 2:
        return float("nan")
    return float(np.corrcoef(rank_f, rank_r)[0, 1])


def ic_newey_west_se(
    feature: pd.Series, forward_return: pd.Series, max_lag: int
) -> Tuple[float, float]:
    rank_f, rank_r = _aligned_ranks(feature, forward_return)
    n = len(rank_f)
    if n < 2:
        return float("nan"), float("nan")

    std_f = rank_f.std(ddof=0)
    std_r = rank_r.std(ddof=0)
    if std_f == 0 or std_r == 0:
        return float("nan"), float("nan")
    z_f = (rank_f - rank_f.mean()) / std_f
    z_r = (rank_r - rank_r.mean()) / std_r
    prod = z_f * z_r

    ic = float(prod.mean())
    demeaned = prod - ic

    effective_max_lag = max(0, min(max_lag, n - 1))
    gammas = _autocovariances_fft(demeaned, effective_max_lag)
    weights = 1.0 - np.arange(1, effective_max_lag + 1) / (effective_max_lag + 1)
    nw_var = gammas[0] + 2.0 * float(np.dot(weights, gammas[1:]))

    se = float(np.sqrt(max(nw_var, 0.0) / n))
    return ic, se


def _autocovariances_fft(x: np.ndarray, max_lag: int) -> np.ndarray:
    n = len(x)
    size = 1
    while size < 2 * n:
        size *= 2
    fx = np.fft.rfft(x, n=size)
    acf_full = np.fft.irfft(fx * np.conjugate(fx), n=size)
    return acf_full[: max_lag + 1] / n


def _stationary_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / block_size
    jump = rng.random(n) < p
    jump[0] = True  # first position always starts a new block
    block_id = np.cumsum(jump) - 1
    block_start_pos = np.flatnonzero(jump)
    offset_in_block = np.arange(n) - block_start_pos[block_id]
    block_origin = rng.integers(0, n, size=block_start_pos.shape[0])
    return (block_origin[block_id] + offset_in_block) % n


def ic_block_bootstrap(
    feature: pd.Series,
    forward_return: pd.Series,
    block_size: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rank_f, rank_r = _aligned_ranks(feature, forward_return)
    n = len(rank_f)
    if n < 2:
        return float("nan"), float("nan"), float("nan")

    ic_hat = float(np.corrcoef(rank_f, rank_r)[0, 1])

    rng = np.random.default_rng(seed)
    boot_ics = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = _stationary_bootstrap_indices(n, block_size, rng)
        rf, rr = rank_f[idx], rank_r[idx]
        std_rf, std_rr = rf.std(ddof=0), rr.std(ddof=0)
        if std_rf == 0 or std_rr == 0:
            boot_ics[b] = np.nan
        else:
            boot_ics[b] = np.corrcoef(rf, rr)[0, 1]

    ci_lo, ci_hi = np.nanpercentile(boot_ics, [2.5, 97.5])
    return ic_hat, float(ci_lo), float(ci_hi)


def ic_decay_curve(
    df: pd.DataFrame,
    feature_col: str,
    label_kind: Literal["mid", "micro", "trade"],
    horizons_ns: List[int],
    se_method: Literal["nw", "boot"] = "nw",
    block_size: Optional[int] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    time_ns = df["time_ns"].to_numpy()
    mean_interevent_ns = float(np.diff(time_ns).mean())

    rows = []
    for horizon_ns in horizons_ns:
        label = _format_horizon(horizon_ns)
        label_col = f"ret_{label_kind}_{label}"
        feature = df[feature_col]
        forward_return = df[label_col]
        mask = feature.notna() & forward_return.notna()
        n_eff = int(mask.sum())
        ret_std = float(forward_return[mask].std(ddof=0)) if n_eff > 1 else float("nan")

        if se_method == "nw":
            max_lag = int(np.ceil(horizon_ns / mean_interevent_ns) * 4)
            ic, se = ic_newey_west_se(feature, forward_return, max_lag=max_lag)
            ci_lo, ci_hi = ic - Z_95 * se, ic + Z_95 * se
        elif se_method == "boot":
            b = (
                block_size
                if block_size is not None
                else max(5, int(round(2 * horizon_ns / mean_interevent_ns)))
            )
            ic, ci_lo, ci_hi = ic_block_bootstrap(
                feature, forward_return, block_size=b, n_boot=n_boot, seed=seed
            )
            se = (ci_hi - ci_lo) / (2 * Z_95)
        else:
            raise ValueError(f"unknown se_method {se_method!r}, expected 'nw' or 'boot'")

        rows.append(
            {
                "horizon_ns": horizon_ns,
                "horizon": label,
                "ic": ic,
                "se": se,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "n_eff": n_eff,
                "ret_std": ret_std,
            }
        )

    return pd.DataFrame(rows)
