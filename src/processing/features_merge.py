from __future__ import annotations

"""
Merge order-flow features (1s) with rolling Volume Profile levels via as-of join.
"""

import os
import numpy as np
import pandas as pd

FEATS_PATH = "data/derived/features_full_1s.parquet"
PROFILE_PATH = "data/derived/volume_profile_rolling.parquet"
OUT_PATH = "data/derived/features_merged_1s.parquet"


def _load_feats(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Order-flow feature file not found: {path}")
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    return df


def _load_profile(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Rolling profile file not found: {path}")
    pf = pd.read_parquet(path)
    pf["ts"] = pd.to_datetime(pf["ts"], utc=True)
    pf = pf.sort_values(["symbol", "ts"]).drop_duplicates(["symbol", "ts"], keep="last")

    # carry a copy of the profile timestamp through the asof-merge
    pf["profile_ts"] = pf["ts"]

    # ensure columns exist even on tiny sets
    for c in ["poc","vah","val","hvn1","hvn2","hvn3","lvn1","lvn2","lvn3","total_vol","varea_ratio","window","cadence"]:
        if c not in pf.columns:
            pf[c] = np.nan
    return pf


def _bps(dist_abs: float, ref: float) -> float:
    if not np.isfinite(dist_abs) or not np.isfinite(ref) or ref <= 0:
        return np.nan
    return (dist_abs / ref) * 1e4


def merge_features_with_profile(
    feats_path: str = FEATS_PATH,
    profile_path: str = PROFILE_PATH,
    out_path: str = OUT_PATH,
) -> None:

    feats = _load_feats(feats_path)
    prof = _load_profile(profile_path)

    parts = []
    for sym, df_sym in feats.groupby("symbol", sort=False):
        pf_sym = prof[prof["symbol"] == sym]
        if pf_sym.empty:
            # fill NAs if no profile
            df_sym = df_sym.copy()
            for c in ["poc","vah","val","hvn1","hvn2","hvn3","lvn1","lvn2","lvn3",
                      "total_vol","varea_ratio","window","cadence","profile_ts"]:
                if c not in df_sym.columns:
                    df_sym[c] = np.nan
            parts.append(df_sym)
            continue

        df_sym = df_sym.sort_values("ts")
        pf_sym = pf_sym.sort_values("ts")

        m = pd.merge_asof(
            df_sym, pf_sym,
            on="ts",
            by="symbol",
            direction="backward",
            suffixes=("", "_pf"),
        )
        parts.append(m)

    X = pd.concat(parts, ignore_index=True).sort_values(["symbol","ts"]).reset_index(drop=True)

    # Derived distances/flags (optional but helpful)
    mid = X["midprice"].astype(float)
    poc = X["poc"].astype(float)
    vah = X["vah"].astype(float)
    val = X["val"].astype(float)

    X["dist_to_poc_abs"] = np.abs(mid - poc)
    X["dist_to_poc_bp"]  = [_bps(a, p) for a, p in zip(X["dist_to_poc_abs"], mid)]
    X["dist_to_vah_bp"]  = [_bps(abs(v - m), m) for v, m in zip(vah, mid)]
    X["dist_to_val_bp"]  = [_bps(abs(m - v), m) for v, m in zip(val, mid)]

    inside_va = (mid >= val) & (mid <= vah)
    X["in_value_area"] = inside_va.fillna(False)
    X["mid_vs_profile"] = np.where(mid < val, "below_VAL",
                            np.where(mid > vah, "above_VAH",
                                     np.where(inside_va, "inside_VA", "unknown")))

    # keep a tidy order; tolerate missing cols on tiny sets
    keep_first = [c for c in [
        "ts","symbol","midprice","spread_bp",
        "book_imb_pref","avr_1s","delta_1s","cvd",
        "bid_net_liq_1s","ask_net_liq_1s","queue_imb_top1","d_queue_imb_1s",
        "d_book_imb_pref_1s","mid_ret_1s"
    ] if c in X.columns]
    profile_cols = [c for c in [
        "poc","val","vah","hvn1","hvn2","hvn3","lvn1","lvn2","lvn3",
        "total_vol","varea_ratio","window","cadence","profile_ts"
    ] if c in X.columns]
    dist_cols = [c for c in [
        "dist_to_poc_abs","dist_to_poc_bp","dist_to_val_bp","dist_to_vah_bp",
        "in_value_area","mid_vs_profile"
    ] if c in X.columns]

    ordered = keep_first + dist_cols + profile_cols + [c for c in X.columns if c not in set(keep_first + dist_cols + profile_cols)]
    X = X[ordered]
    # Ensure time_since_profile_s exists for signal filters
    if "profile_ts" in X.columns:
        X["time_since_profile_s"] = (X["ts"] - X["profile_ts"]).dt.total_seconds().astype("float").abs()
    else:
        X["time_since_profile_s"] = np.nan
    
        
    # Break flags (VAL/VAH)
    X = X.sort_values(["symbol","ts"]).reset_index(drop=True)
    prev_mid = X.groupby("symbol")["midprice"].shift(1)

    X["broke_VAL_up"]   = ((prev_mid < X["val"]) & (X["midprice"] >= X["val"])).astype("Int8")
    X["broke_VAL_down"] = ((prev_mid >= X["val"]) & (X["midprice"] <  X["val"])).astype("Int8")
    X["broke_VAH_up"]   = ((prev_mid <= X["vah"]) & (X["midprice"] >  X["vah"])).astype("Int8")
    X["broke_VAH_down"] = ((prev_mid >  X["vah"]) & (X["midprice"] <= X["vah"])).astype("Int8")


    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    X.to_parquet(out_path, index=False)
    print(f"[OK] Saved {len(X):,} merged rows → {out_path}")


if __name__ == "__main__":
    merge_features_with_profile()
