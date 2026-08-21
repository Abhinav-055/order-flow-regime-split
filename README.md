# Order Book Imbalance & Order Flow Imbalance: A Tick-Size Regime Split

Does level-1 queue imbalance predict short-horizon price movement on every stock, or only on some? This project evaluates two order-book-derived signals — level-1 queue imbalance and order flow imbalance (OFI) — against three forward-return definitions across nine horizons (100ms–60s), on five NASDAQ names (AAPL, MSFT, GOOG, INTC, AMZN) using LOBSTER limit order book data for 2012-06-21.

**Headline result:** queue imbalance is regime-dependent, not universal. On tick-constrained, small-tick names (MSFT, INTC) it retains 0.12–0.20 IC (Spearman rank correlation with the forward trade-price return) at a full 60-second horizon. On large-tick names (AAPL, GOOG, AMZN) it is statistically indistinguishable from zero at *every* horizon evaluated, starting from 100ms. OFI shows no comparable split (0.31–0.44 IC at 100ms across all five tickers) — but a decomposition into post-trade vs. quiescent periods, and same-side vs. opposite-side order flow, shows a meaningful share of that apparent universality is short-term order-flow persistence (momentum continuation of the last trade), not independent information.

Along the way, the project derives a closed-form identity — `micro_price - mid_price = (spread/2) × queue_imbalance_l1` — that explains why the same feature can show opposite-signed predictive correlation depending on which of two closely related price series is used as the forward-return label. That's the project's case study for why label choice in this kind of research is a substantive methodological decision, not an implementation detail.


## Quick facts

| | MSFT | INTC | AAPL | GOOG | AMZN |
|---|---|---|---|---|---|
| Regime | small-tick | small-tick | large-tick | large-tick | large-tick |
| Mean price | $30.55 | $27.05 | $583.15 | $570.78 | $222.72 |
| Median spread (bps) | 3.29 | 3.73 | 2.56 | 4.89 | 5.81 |
| Queue-imbalance IC @ 60s | 0.122 | 0.201 | 0.008 | 0.004 | 0.015 |
| OFI IC @ 100ms | 0.336 | 0.324 | 0.408 | 0.315 | 0.440 |

## Reproduce

```bash
pip install -r requirements.txt
python src/download_data.py       # pulls LOBSTER sample files from HuggingFace
python src/verify_data.py         # row-count / sanity check on the raw CSVs

jupyter nbconvert --to notebook --execute --inplace notebooks/01_ingest_sanity.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_features_labels.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_ic_decay.ipynb   # ~15-20 min, block bootstrap
jupyter nbconvert --to notebook --execute --inplace notebooks/04_analysis.ipynb
```

Raw data (~580MB) is not committed to this repo — `download_data.py` re-pulls it from the HuggingFace mirror. Figures and result tables *are* committed under `results/`, so the findings can be reviewed without re-running anything.

## Notebooks

| Notebook | Contents |
|---|---|
| [01_ingest_sanity.ipynb](notebooks/01_ingest_sanity.ipynb) | Load + sanity-check all 5 tickers: event-type counts, spread/price ranges, hidden-execution shares |
| [02_features_labels.ipynb](notebooks/02_features_labels.ipynb) | Feature/label construction on AAPL; micro-price vs. mid-price divergence across all 5 tickers; no-look-ahead verification |
| [03_ic_decay.ipynb](notebooks/03_ic_decay.ipynb) | Full 6-feature × 5-ticker × 3-label IC decay grid; headline OFI result with Newey-West + bootstrap cross-check |
| [04_analysis.ipynb](notebooks/04_analysis.ipynb) | Post-trade/quiescent and same-side/opposite-side decomposition; cost overlay; cross-sectional summary tables |

## Key figures & tables

- `results/figures/regime_preview_queue_imbalance_l1_trade.png` — the headline regime split
- `results/figures/headline_ic_decay.png` — OFI vs. trade-price return, all 5 tickers
- `results/figures/decomposition_post_vs_quiescent_ofi.png` / `decomposition_same_vs_opposite_side_ofi.png` — mechanism decomposition
- `results/tables/cross_sectional_qi.csv` / `cross_sectional_ofi.csv` — half-life, zero-crossing, tradeable horizon per ticker

## Project structure

```
lobster_project/
├── data/                    # raw LOBSTER CSVs (gitignored; run download_data.py)
├── src/
│   ├── download_data.py / verify_data.py
│   ├── ingest.py            # message + orderbook -> unified event-time frame
│   ├── trade_signing.py     # LOBSTER direction -> aggressor sign
│   ├── sanity_checks.py     # diagnostics + mid/spread plots
│   ├── features.py          # queue imbalance, micro-price, OFI, trade-sign features
│   ├── labels.py            # forward-return labels + coverage reporting
│   ├── evaluate.py          # IC, Newey-West SE, block bootstrap, decay curves
│   ├── plots.py             # IC decay + label-comparison plotting
│   ├── decomposition.py     # post-trade/quiescent, same/opposite-side splits
│   ├── cost_overlay.py      # tradeable-horizon cost model
│   └── cross_sectional.py   # half-life / zero-crossing summary tables
├── notebooks/                # 01-04, run in order
├── results/
│   ├── figures/
│   └── tables/
├── README.md
└── requirements.txt
```

## Data format notes

- **Prices** are integer units of $0.0001 — divide by 10,000 for dollars.
- **Timestamps** are seconds after midnight with microsecond precision.
- Message file columns: `time, event_type, order_id, size, price, direction`.
- Orderbook file columns (per level): `ask_price, ask_size, bid_price, bid_size`.
- `event_type`: 1 = new limit order, 2 = partial cancel, 3 = full cancel, 4 = visible execution, 5 = hidden execution, 6 = cross trade, 7 = trading halt.

Data source: LOBSTER sample files (Huang & Polak 2011), mirrored on HuggingFace at [`totalorganfailure/lobster-data`](https://huggingface.co/datasets/totalorganfailure/lobster-data).
