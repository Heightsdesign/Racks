from __future__ import annotations

"""Builds rolling volume profiles and extracts POC/VA/HVN/LVN levels."""
"""
Volume Profile builder (rolling and session) from trade prints.

Inputs
------
- data/raw/trades.parquet
    Columns: ts(ms), symbol, side('buy'/'sell'), price, qty

Outputs
-------
- data/derived/volume_profile_rolling.parquet
    Columns (per timestamp & symbol):
      ts, symbol, window, cadence, poc, vah, val, total_vol,
      varea_vol, varea_ratio, hvn1, hvn2, hvn3, lvn1, lvn2, lvn3

- (optional) data/derived/volume_profile_hist.parquet  [long form]
    Columns:
      ts, symbol, window, cadence, bin_low, bin_high, vol

Notes
-----
- Rolling profile computes a histogram over the last `window`
  ending at each cadence timestamp (e.g., every 5s over the last 2h).
- Session profile aggregates per calendar session (UTC by default).
- Value Area is computed as a contiguous region around POC that holds ~70% of volume.
- HVN/LVN are top/bottom local nodes (by volume) excluding the POC bin.

Caveats
-------
- Building per-second histograms can be heavy on large windows. Start with
  cadence='5s' and window='2H' and scale as needed.
"""


import os
from dataclasses import dataclass
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd


TRADES_PATH = "data/raw/trades.parquet"
OUT_ROLLING = "data/derived/volume_profile_rolling.parquet"
OUT_HIST = "data/derived/volume_profile_hist.parquet"


# ----------------------------- helpers ---------------------------------------

@dataclass
class ProfileResult:
    poc: float
    vah: float
    val: float
    total_vol: float
    varea_vol: float
    varea_ratio: float
    hvns: List[float]
    lvns: List[float]


def _load_trades(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trades file not found: {path}")
    t = pd.read_parquet(path)
    t["ts"] = pd.to_datetime(t["ts"], unit="ms", utc=True)
    t = t.sort_values(["symbol", "ts"]).reset_index(drop=True)
    # keep only what we need
    return t[["ts", "symbol", "price", "qty"]]


def _auto_bins(prices: np.ndarray, bins: int = 200) -> np.ndarray:
    """Adaptive bin edges from price min/max with a small padding."""
    pmin, pmax = float(np.min(prices)), float(np.max(prices))
    if pmin == pmax:  # edge case
        pmin *= 0.9995
        pmax *= 1.0005
    pad = 0.001 * (pmax - pmin)
    return np.linspace(pmin - pad, pmax + pad, bins + 1)


def _fixed_step_bins(pmin: float, pmax: float, step: float) -> np.ndarray:
    lo = np.floor(pmin / step) * step
    hi = np.ceil(pmax / step) * step
    # ensure at least a couple of bins
    if hi <= lo:
        hi = lo + step * 2
    n = int(np.ceil((hi - lo) / step))
    return lo + np.arange(n + 1) * step


def _value_area_from_hist(hist: np.ndarray, edges: np.ndarray, target_ratio: float = 0.70) -> Tuple[float, float, float]:
    """
    Compute POC and Value Area bounds as a contiguous region around POC
    that holds ~target_ratio of total volume.
    Returns: poc_price, val, vah
    """
    total = hist.sum()
    if total <= 0:
        mid = (edges[0] + edges[-1]) / 2
        return mid, edges[0], edges[-1]

    poc_bin = int(np.argmax(hist))
    val_idx = poc_bin
    vah_idx = poc_bin
    acc = hist[poc_bin]

    # expand outwards choosing the side with larger adjacent volume
    left = poc_bin - 1
    right = poc_bin + 1
    while acc / total < target_ratio and (left >= 0 or right < len(hist)):
        left_vol = hist[left] if left >= 0 else -1.0
        right_vol = hist[right] if right < len(hist) else -1.0
        if right_vol >= left_vol:
            acc += max(right_vol, 0.0)
            vah_idx = right
            right += 1
        else:
            acc += max(left_vol, 0.0)
            val_idx = left
            left -= 1

    # map bin indices to price levels (midpoints)
    def _bin_mid(i): return 0.5 * (edges[i] + edges[i + 1])
    poc_px = _bin_mid(poc_bin)
    val = edges[val_idx]
    vah = edges[vah_idx + 1]
    return poc_px, val, vah


def _hvn_lvn(hist: np.ndarray, edges: np.ndarray, k: int = 3, exclude_idx: Optional[int] = None) -> Tuple[List[float], List[float]]:
    """
    Extract top-k HVNs (peaks) and LVNs (troughs) by bin volume.
    Simple heuristic: sort by volume; for LVN, invert hist then do the same.
    Exclude the POC bin index if provided.
    """
    idx = np.arange(len(hist))
    # HVNs
    hv_idx = idx[np.argsort(hist)[::-1]]
    hv_list = []
    for i in hv_idx:
        if exclude_idx is not None and i == exclude_idx:
            continue
        hv_list.append(0.5 * (edges[i] + edges[i + 1]))
        if len(hv_list) >= k:
            break
    # LVNs
    lv_idx = idx[np.argsort(hist)]
    lv_list = []
    for i in lv_idx:
        if exclude_idx is not None and i == exclude_idx:
            continue
        lv_list.append(0.5 * (edges[i] + edges[i + 1]))
        if len(lv_list) >= k:
            break
    return hv_list, lv_list


def _profile_from_slice(prices: np.ndarray,
                        qtys: np.ndarray,
                        bins: Optional[int] = 200,
                        price_step: Optional[float] = None) -> Tuple[ProfileResult, np.ndarray, np.ndarray]:
    """Build histogram from a trade slice and compute profile stats."""
    if len(prices) == 0:
        # empty slice: return NaNs to be handled upstream
        res = ProfileResult(np.nan, np.nan, np.nan, 0.0, 0.0, 0.0, [], [])
        return res, np.array([]), np.array([0.0, 1.0])

    if price_step and price_step > 0:
        edges = _fixed_step_bins(float(np.min(prices)), float(np.max(prices)), price_step)
    else:
        edges = _auto_bins(prices, bins=bins or 200)

    hist, edges = np.histogram(prices, bins=edges, weights=qtys)

    total = float(hist.sum())
    poc_bin = int(np.argmax(hist)) if total > 0 else 0
    poc_px, val, vah = _value_area_from_hist(hist, edges, target_ratio=0.70)
    hvns, lvns = _hvn_lvn(hist, edges, k=3, exclude_idx=poc_bin)

    varea_mask = (edges[:-1] >= val) & (edges[1:] <= vah)
    varea_vol = float(hist[varea_mask].sum())
    varea_ratio = (varea_vol / total) if total > 0 else 0.0

    res = ProfileResult(
        poc=float(poc_px),
        vah=float(vah),
        val=float(val),
        total_vol=total,
        varea_vol=varea_vol,
        varea_ratio=float(varea_ratio),
        hvns=[float(x) for x in hvns],
        lvns=[float(x) for x in lvns],
    )
    return res, hist, edges


# ----------------------------- rolling profile --------------------------------

def build_rolling_profile(
    trades_path: str = TRADES_PATH,
    out_profile_path: str = OUT_ROLLING,
    out_hist_path: Optional[str] = None,
    *,
    window: str = "2H",
    cadence: str = "5s",
    bins: int = 200,
    price_step: Optional[float] = None,
) -> None:
    """
    Compute rolling Volume Profile per symbol.

    Parameters
    ----------
    window : str
        Pandas offset alias for lookback window (e.g., '1H', '2H').
    cadence : str
        Sampling cadence for output timestamps (e.g., '1s', '5s', '15s').
    bins : int
        Number of price bins if price_step is None.
    price_step : float | None
        Fixed bin step size (e.g., 1.0 for $1 bins). Overrides `bins` if set.
    """
    t = _load_trades(trades_path)

    rows = []
    hist_rows = []
    os.makedirs(os.path.dirname(out_profile_path), exist_ok=True)
    if out_hist_path:
        os.makedirs(os.path.dirname(out_hist_path), exist_ok=True)

    for sym, df in t.groupby("symbol"):
        df = df.sort_values("ts")
        # timestamps at cadence; we’ll window back from each tick
        anchors = pd.date_range(df["ts"].min().floor(cadence),
                                df["ts"].max().ceil(cadence),
                                freq=cadence, tz="UTC")
        df = df.set_index("ts")

        for ts in anchors:
            start = ts - pd.Timedelta(window)
            sl = df.loc[start:ts]
            if sl.empty:
                continue

            prices = sl["price"].to_numpy(dtype=float)
            qtys = sl["qty"].to_numpy(dtype=float)
            res, hist, edges = _profile_from_slice(prices, qtys, bins=bins, price_step=price_step)

            rows.append({
                "ts": ts, "symbol": sym, "window": window, "cadence": cadence,
                "poc": res.poc, "vah": res.vah, "val": res.val,
                "total_vol": res.total_vol, "varea_vol": res.varea_vol, "varea_ratio": res.varea_ratio,
                "hvn1": res.hvns[0] if len(res.hvns) > 0 else np.nan,
                "hvn2": res.hvns[1] if len(res.hvns) > 1 else np.nan,
                "hvn3": res.hvns[2] if len(res.hvns) > 2 else np.nan,
                "lvn1": res.lvns[0] if len(res.lvns) > 0 else np.nan,
                "lvn2": res.lvns[1] if len(res.lvns) > 1 else np.nan,
                "lvn3": res.lvns[2] if len(res.lvns) > 2 else np.nan,
            })

            if out_hist_path and len(hist) > 0:
                # store long-form histogram rows
                for i in range(len(hist)):
                    hist_rows.append({
                        "ts": ts, "symbol": sym, "window": window, "cadence": cadence,
                        "bin_low": float(edges[i]), "bin_high": float(edges[i+1]),
                        "vol": float(hist[i]),
                    })

    prof_df = pd.DataFrame(rows)
    if not prof_df.empty:
        prof_df.to_parquet(out_profile_path, index=False)
    if out_hist_path and hist_rows:
        pd.DataFrame(hist_rows).to_parquet(out_hist_path, index=False)

    print(f"[OK] Saved rolling profile: {len(prof_df):,} rows → {out_profile_path}")
    if out_hist_path:
        print(f"[OK] Saved histograms: {len(hist_rows):,} rows → {out_hist_path}")


# ----------------------------- session profile --------------------------------

def build_session_profile(
    trades_path: str = TRADES_PATH,
    out_profile_path: str = "data/derived/volume_profile_session.parquet",
    out_hist_path: Optional[str] = None,
    *,
    session_tz: str = "UTC",
    bins: int = 300,
    price_step: Optional[float] = None,
) -> None:
    """
    Compute session (daily) Volume Profile per symbol.

    Parameters
    ----------
    session_tz : str
        Timezone for session boundaries (default UTC).
    bins : int
        Number of price bins if price_step is None.
    price_step : float | None
        Fixed bin step size; overrides `bins` if set.
    """
    t = _load_trades(trades_path)

    # derive session date by tz
    t["session"] = t["ts"].dt.tz_convert(session_tz).dt.date

    rows = []
    hist_rows = []
    os.makedirs(os.path.dirname(out_profile_path), exist_ok=True)
    if out_hist_path:
        os.makedirs(os.path.dirname(out_hist_path), exist_ok=True)

    for (sym, sess), df in t.groupby(["symbol", "session"]):
        prices = df["price"].to_numpy(dtype=float)
        qtys = df["qty"].to_numpy(dtype=float)
        res, hist, edges = _profile_from_slice(prices, qtys, bins=bins, price_step=price_step)

        rows.append({
            "symbol": sym, "session": str(sess), "poc": res.poc,
            "vah": res.vah, "val": res.val,
            "total_vol": res.total_vol, "varea_vol": res.varea_vol, "varea_ratio": res.varea_ratio,
            "hvn1": res.hvns[0] if len(res.hvns) > 0 else np.nan,
            "hvn2": res.hvns[1] if len(res.hvns) > 1 else np.nan,
            "hvn3": res.hvns[2] if len(res.hvns) > 2 else np.nan,
            "lvn1": res.lvns[0] if len(res.lvns) > 0 else np.nan,
            "lvn2": res.lvns[1] if len(res.lvns) > 1 else np.nan,
            "lvn3": res.lvns[2] if len(res.lvns) > 2 else np.nan,
        })

        if out_hist_path and len(hist) > 0:
            for i in range(len(hist)):
                hist_rows.append({
                    "symbol": sym, "session": str(sess),
                    "bin_low": float(edges[i]), "bin_high": float(edges[i+1]),
                    "vol": float(hist[i]),
                })

    prof_df = pd.DataFrame(rows)
    if not prof_df.empty:
        prof_df.to_parquet(out_profile_path, index=False)
    if out_hist_path and hist_rows:
        pd.DataFrame(hist_rows).to_parquet(out_hist_path, index=False)

    print(f"[OK] Saved session profile: {len(prof_df):,} rows → {out_profile_path}")
    if out_hist_path:
        print(f"[OK] Saved session histograms: {len(hist_rows):,} rows → {out_hist_path}")


# ----------------------------- CLI entrypoints --------------------------------

if __name__ == "__main__":
    # Example: build a 2H rolling profile every 5s with adaptive bins.
    build_rolling_profile(
        trades_path=TRADES_PATH,
        out_profile_path=OUT_ROLLING,
        out_hist_path=None,          # set to OUT_HIST if you want the full hist table
        window="2H",
        cadence="5s",
        bins=220,
        price_step=None,             # or e.g., price_step=5.0 for $5 bins
    )

    # Example: daily session profiles (UTC)
    # build_session_profile(
    #     trades_path=TRADES_PATH,
    #     out_profile_path="data/derived/volume_profile_session.parquet",
    #     out_hist_path=None,
    #     session_tz="UTC",
    #     bins=300,
    #     price_step=None,
    # )
