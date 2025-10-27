"""
Order-flow feature engineering (enhanced) from 1s snapshots + trades.

Inputs
------
- data/derived/book_snapshots_1s.parquet  (from enhanced snapshot_builder)
    Must include columns like:
      ts, symbol, best_bid, best_ask, midprice, spread,
      queue_bid0, queue_ask0, queue_imb_top1,
      bid_add_1s, bid_pull_1s, ask_add_1s, ask_pull_1s,
      bid_vol_top{K}, ask_vol_top{K}, book_imb_top{K}, ...
      d_spread_1s, d_queue_imb_top1_1s, d_book_imb_top{K}_1s

- data/raw/trades.parquet   (optional but recommended)
    Columns: ts(ms), symbol, side('buy'/'sell'), price, qty

Output
------
- data/derived/features_full_1s.parquet
    Clean, modeling-ready features at 1s cadence per symbol.

Notes
-----
- Robust to missing optional columns: uses fallbacks or fills with 0.
- Adds lags & simple rolling stats suited to short-horizon modeling.
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd

SNAP_PATH = "data/derived/book_snapshots_1s.parquet"
TRADES_PATH = "data/raw/trades.parquet"            # can be absent; handled gracefully
OUT_PATH = "data/derived/features_full_1s.parquet"

# Which top-K bucket to prefer for book imbalance if present
PREF_TOPK = 5

# Rolling windows (in seconds) for microstructure stats
ROLL_WINDOWS = (5, 15, 30, 60)

# -----------------------------------------------------------------------------
# Loading helpers
# -----------------------------------------------------------------------------

def _ensure_cols(df: pd.DataFrame, cols: Iterable[str], fill=0.0) -> pd.DataFrame:
    for c in cols:
        if c not in df.columns:
            df[c] = fill
    return df

def _load_snapshots(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Snapshot file not found: {path}")
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    return df

def _load_trades_agg_1s(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    t = pd.read_parquet(path)
    t["ts"] = pd.to_datetime(t["ts"], unit="ms", utc=True).dt.floor("1s")
    t["buy_vol"]  = np.where(t["side"] == "buy",  t["qty"], 0.0)
    t["sell_vol"] = np.where(t["side"] == "sell", t["qty"], 0.0)
    g = t.groupby(["symbol", "ts"], observed=True).agg(
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        tot_vol=("qty", "sum"),
    )
    g["delta_1s"] = g["buy_vol"] - g["sell_vol"]
    g["avr_1s"]   = np.where(g["tot_vol"] > 0, g["buy_vol"] / g["tot_vol"], 0.5)
    g = g.sort_index()
    g["cvd"] = g.groupby(level=0)["delta_1s"].cumsum()
    return g.reset_index()

# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------

def _select_book_imbalance(snap: pd.DataFrame, topk: int) -> pd.Series:
    """Pick book imbalance from preferred topK if present, else fallback."""
    col_pref = f"book_imb_top{topk}"
    if col_pref in snap.columns:
        return snap[col_pref]
    # try descending fallbacks
    for k in (10, 5, 3, 1):
        c = f"book_imb_top{k}"
        if c in snap.columns:
            return snap[c]
    # last resort: queue imbalance at top1
    return snap.get("queue_imb_top1", pd.Series(0.0, index=snap.index))

def _make_base_features(snap: pd.DataFrame) -> pd.DataFrame:
    df = snap.copy()

    # Ensure expected columns exist
    expected = [
        "best_bid","best_ask","midprice","spread",
        "queue_bid0","queue_ask0","queue_imb_top1",
        "bid_add_1s","bid_pull_1s","ask_add_1s","ask_pull_1s",
    ]
    _ensure_cols(df, expected, fill=0.0)

    # Spread (bps) and mid returns
    df["spread_bp"]  = np.where(df["midprice"] > 0, (df["spread"] / df["midprice"]) * 1e4, np.nan)
    df["mid_ret_1s"] = df.groupby("symbol")["midprice"].pct_change().fillna(0.0)

    # Preferred book imbalance + its delta if available
    df["book_imb_pref"] = _select_book_imbalance(df, PREF_TOPK)
    dcol = f"d_book_imb_top{PREF_TOPK}_1s"
    if dcol in df.columns:
        df["d_book_imb_pref_1s"] = df[dcol].fillna(0.0)
    else:
        df["d_book_imb_pref_1s"] = df.groupby("symbol")["book_imb_pref"].diff().fillna(0.0)

    # Queue imbalance delta (top1)
    if "d_queue_imb_top1_1s" in df.columns:
        df["d_queue_imb_1s"] = df["d_queue_imb_top1_1s"].fillna(0.0)
    else:
        df["d_queue_imb_1s"] = df.groupby("symbol")["queue_imb_top1"].diff().fillna(0.0)

    # Microprice & MPI if present; otherwise synthesize a simple MPI
    if "microprice" not in df.columns:
        df["microprice"] = np.where(
            (df["queue_bid0"] + df["queue_ask0"]) > 0,
            (df["queue_ask0"] * df["best_bid"] + df["queue_bid0"] * df["best_ask"]) / (df["queue_bid0"] + df["queue_ask0"]),
            np.nan
        )
    df["mpi"] = np.where(
        (df["queue_bid0"] + df["queue_ask0"]) > 0,
        (df["queue_bid0"] - df["queue_ask0"]) / (df["queue_bid0"] + df["queue_ask0"]),
        0.0
    )

    # Liquidity dynamics (adds/pulls) net flows
    df["bid_net_liq_1s"] = df["bid_add_1s"] - df["bid_pull_1s"]
    df["ask_net_liq_1s"] = df["ask_add_1s"] - df["ask_pull_1s"]

    return df

def _add_trades(df: pd.DataFrame, trades_1s: pd.DataFrame | None) -> pd.DataFrame:
    if trades_1s is None:
        # Insert neutral placeholders
        df["buy_vol"] = 0.0
        df["sell_vol"] = 0.0
        df["tot_vol"] = 0.0
        df["delta_1s"] = 0.0
        df["avr_1s"] = 0.5
        df["cvd"] = 0.0
        return df

    out = df.merge(trades_1s, on=["symbol", "ts"], how="left")
    for c, val in (("buy_vol", 0.0), ("sell_vol", 0.0), ("tot_vol", 0.0),
                   ("delta_1s", 0.0), ("avr_1s", 0.5), ("cvd", 0.0)):
        out[c] = out[c].fillna(val)
    return out

def _add_lags_and_rolls(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)

    # Useful base columns for lag/roll
    base_cols = [
        "mid_ret_1s", "spread_bp",
        "book_imb_pref", "d_book_imb_pref_1s",
        "queue_imb_top1", "d_queue_imb_1s",
        "mpi",
        "bid_net_liq_1s", "ask_net_liq_1s",
        "buy_vol", "sell_vol", "tot_vol", "delta_1s", "avr_1s",
    ]
    for col in base_cols:
        if col not in df.columns:  # safety
            df[col] = 0.0

    # 1–3 second lags (very common for microstructure)
    for col in base_cols:
        for L in (1, 2, 3):
            df[f"{col}_lag{L}"] = df.groupby("symbol")[col].shift(L).fillna(0.0)

    # Rolling means / sums / stds
    for W in ROLL_WINDOWS:
        grp = df.groupby("symbol", group_keys=False)
        df[f"book_imb_pref_mean_{W}s"] = grp["book_imb_pref"].rolling(W).mean().reset_index(level=0, drop=True).fillna(0.0)
        df[f"queue_imb_top1_mean_{W}s"] = grp["queue_imb_top1"].rolling(W).mean().reset_index(level=0, drop=True).fillna(0.0)
        df[f"avr_mean_{W}s"]            = grp["avr_1s"].rolling(W).mean().reset_index(level=0, drop=True).fillna(0.0)
        df[f"delta_sum_{W}s"]           = grp["delta_1s"].rolling(W).sum().reset_index(level=0, drop=True).fillna(0.0)
        df[f"totvol_sum_{W}s"]          = grp["tot_vol"].rolling(W).sum().reset_index(level=0, drop=True).fillna(0.0)
        df[f"spread_bp_mean_{W}s"]      = grp["spread_bp"].rolling(W).mean().reset_index(level=0, drop=True).fillna(0.0)
        df[f"mid_ret_std_{W}s"]         = grp["mid_ret_1s"].rolling(W).std().reset_index(level=0, drop=True).fillna(0.0)

        # liquidity nets
        df[f"bid_net_liq_sum_{W}s"]     = grp["bid_net_liq_1s"].rolling(W).sum().reset_index(level=0, drop=True).fillna(0.0)
        df[f"ask_net_liq_sum_{W}s"]     = grp["ask_net_liq_1s"].rolling(W).sum().reset_index(level=0, drop=True).fillna(0.0)

    return df

# -----------------------------------------------------------------------------
# Public entry point
# -----------------------------------------------------------------------------

def build_features_full(
    snap_path: str = SNAP_PATH,
    trades_path: str = TRADES_PATH,
    out_path: str = OUT_PATH,
) -> None:
    snap = _load_snapshots(snap_path)
    trades_1s = _load_trades_agg_1s(trades_path)

    base = _make_base_features(snap)
    joined = _add_trades(base, trades_1s)
    full = _add_lags_and_rolls(joined)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    full.to_parquet(out_path, index=False)
    print(f"[OK] Saved {len(full):,} rows → {out_path}")

if __name__ == "__main__":
    build_features_full()
