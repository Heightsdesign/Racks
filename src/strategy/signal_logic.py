"""
Strategy signal scaffolds for order-flow + volume-profile setups.

Reads: data/derived/features_merged_1s.parquet
Exposes: build_signals(df, params) -> DataFrame with 'sig' in {-1, 0, 1}

Strategies included (toggle in params['modes']):
  - 'val_reject': Reversion long near VAL, short near VAH with OF support
  - 'vah_momo' : Momentum breakout beyond VAH/VAL with thinning/AVR filter
  - 'poc_revert': Mean-revert towards POC when stretched and OF turns

All thresholds are configurable via the 'params' dict below. Start small and tune.
"""

from __future__ import annotations
import pandas as pd
import numpy as np

DEFAULT_PARAMS = {
    "modes": ["val_reject", "vah_momo", "poc_revert"],
    # Common filters
    "min_spread_bp": 0.5,          # ignore ultra-tight spread to avoid noise filters edge cases
    "max_spread_bp": 25.0,         # skip during extreme spreads
    "fresh_profile_s": 900,        # require profile computed within last 15m
    # Order-flow thresholds
    "imb_th": 0.05,                # book_imb_pref must exceed this (abs) for conviction
    "avr_long": 0.55,              # aggressor volume ratio threshold for longs
    "avr_short": 0.45,             # AVR below this for shorts
    "liq_net_th": 0.0,             # require net adds on supporting side
    # VAL rejection
    "val_touch_bp": 10.0,          # within 10 bps of VAL/VAH counts as a test
    "queue_flip_th": 0.02,         # require positive d_queue_imb for longs (neg for shorts)
    # Momentum beyond VA
    "break_confirm_s": 3,          # seconds to confirm a break in the same direction
    "momo_imb_th": 0.03,           # smaller imbalance ok for momentum
    # POC reversion
    "poc_stretch_bp": 30.0,        # distance from POC to consider stretched
    "poc_turn_confirm_s": 3,
}

def _basic_filters(df: pd.DataFrame, p) -> pd.Series:
    ok = (df["spread_bp"].between(p["min_spread_bp"], p["max_spread_bp"])) &          (df["time_since_profile_s"].fillna(1e9) <= p["fresh_profile_s"]) &          df["midprice"].notna() & df["poc"].notna() & df["val"].notna() & df["vah"].notna()
    return ok.fillna(False)

def _within_bps(distance_bp: pd.Series, th: float) -> pd.Series:
    return distance_bp <= th

def sig_val_reject(df: pd.DataFrame, p) -> pd.Series:
    """Fade at VAL/VAH if order-flow supports rejection."""
    near_val = _within_bps(df["dist_to_val_bp"], p["val_touch_bp"])
    near_vah = _within_bps(df["dist_to_vah_bp"], p["val_touch_bp"])

    long_cond = near_val &                 (df["d_queue_imb_1s"] > p["queue_flip_th"]) &                 (df["book_imb_pref"] > p["imb_th"]) &                 (df["avr_1s"] >= p["avr_long"]) &                 (df["bid_net_liq_1s"] > p["liq_net_th"])

    short_cond = near_vah &                  (df["d_queue_imb_1s"] < -p["queue_flip_th"]) &                  (df["book_imb_pref"] < -p["imb_th"]) &                  (df["avr_1s"] <= p["avr_short"]) &                  (df["ask_net_liq_1s"] < -p["liq_net_th"])

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_cond] = 1
    sig[short_cond] = -1
    return sig

def sig_vah_momo(df: pd.DataFrame, p) -> pd.Series:
    """Momentum continuation when breaking outside value area with supportive OF."""
    broke_up = df["broke_VAH_up"] == 1
    broke_dn = df["broke_VAL_down"] == 1

    # Confirm sustained break for N seconds
    conf_up = broke_up.rolling(p["break_confirm_s"]).max() == 1
    conf_dn = broke_dn.rolling(p["break_confirm_s"]).max() == 1

    long_cond = conf_up & (df["avr_1s"] >= p["avr_long"]) & (df["book_imb_pref"] > p["momo_imb_th"]) & (df["ask_net_liq_1s"] <= 0)
    short_cond = conf_dn & (df["avr_1s"] <= p["avr_short"]) & (df["book_imb_pref"] < -p["momo_imb_th"]) & (df["bid_net_liq_1s"] <= 0)

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_cond] = 1
    sig[short_cond] = -1
    return sig

def sig_poc_revert(df: pd.DataFrame, p) -> pd.Series:
    """Mean reversion back to POC when stretched and OF turns inwards."""
    stretched = df["dist_to_poc_bp"] > p["poc_stretch_bp"]
    # turning inwards: book_imb change points towards POC
    turn_down = (df["d_book_imb_pref_1s"] < 0) & (df["book_imb_pref"] < 0)
    turn_up   = (df["d_book_imb_pref_1s"] > 0) & (df["book_imb_pref"] > 0)

    conf_up = turn_up.rolling(DEFAULT_PARAMS["poc_turn_confirm_s"]).max() == 1
    conf_dn = turn_down.rolling(DEFAULT_PARAMS["poc_turn_confirm_s"]).max() == 1

    sig = pd.Series(0, index=df.index, dtype=int)
    above_poc = (df["midprice"] > df["poc"])
    sig[above_poc & stretched & conf_dn] = -1
    sig[(~above_poc) & stretched & conf_up] = 1
    return sig

def build_signals(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Return a copy of df with 'sig' column combining enabled strategies."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    df = df.copy()
    ok = _basic_filters(df, p)

    sig_total = pd.Series(0, index=df.index, dtype=int)
    if "val_reject" in p["modes"]:
        sig_total += sig_val_reject(df, p)
    if "vah_momo" in p["modes"]:
        sig_total += sig_vah_momo(df, p)
    if "poc_revert" in p["modes"]:
        sig_total += sig_poc_revert(df, p)

    sig_total = sig_total.clip(lower=-1, upper=1)
    sig_total = sig_total.where(ok, 0)

    df["sig"] = sig_total
    return df
