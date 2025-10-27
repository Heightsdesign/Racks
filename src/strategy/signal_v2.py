from __future__ import annotations
"""
Signal v2 (refactor without active_mask or 'touch to align' filter):
- 3–5s smoothed microstructure features
- per-component confirmation
- distance + time debounce/hysteresis
- per-row adaptive TP/SL in bps (tp_bp/sl_bp columns)
"""

import numpy as np
import pandas as pd
from datetime import timedelta


DEFAULT_V2 = {
    # modes
    "modes": ["val_reject_v2", "breakout_v2"],

    # smoothing windows (seconds)
    "roll_fast_s": 3,
    "roll_slow_s": 5,

    # proximity to profile levels (bps)
    "val_touch_bp": 35.0,     # near VAL/VAH band for rejection
    "reentry_bps": 15.0,      # hysteresis distance before flipping again

    # order-flow thresholds on smoothed signals
    "imb_th": 0.03,           # |book_imb_pref_mean_3s| threshold
    "qflip_th": 0.0005,       # |d_queue_imb_mean_3s| threshold
    "avr_long": 0.52,         # aggressor ratio smoothed 5s
    "avr_short": 0.48,

    # confirmation + debounce
    "confirm_s": 1,           # NOTE: per-component only
    "debounce_s": 4,          # cooldown between direction changes (per symbol)

    # adaptive TP/SL
    "tp_vol_mult": 2.5,       # multiply recent vol (bps)
    "sl_vol_mult": 3.5,
    "tp_va_mult": 0.20,       # add fraction of VA width (bps)
    "sl_va_mult": 0.30,
    "min_tp_bp": 12.0,        # floors
    "min_sl_bp": 18.0,
    "max_tp_bp": 120.0,       # caps
    "max_sl_bp": 160.0,

    # legacy knobs kept for compatibility (NOT used for hard gating anymore)
    "min_vol_bp": 0.0,
    "min_totvol_3s": 0.0,

    "trend_poc_slope_min": 0.0,   # >0 uptrend, <0 downtrend (we’ll use +/- later)
    "outside_hold_s": 2,          # need to stay outside VA this many secs
    "pullback_bp": 0.0,           # 0 disables pullback requirement

    # book-only mode (ignore tape AVR gates when sparse)
    "book_only": True,

    # breakout band
    "bo_band_min_bp": 4.0,
    "bo_band_max_bp": 18.0,

    # optional soft filters (default off/very loose)
    "delta_abs_min": 0.0,   # require meaningful 3s delta if >0
    "vol_min_bp": 0.0,
    "vol_max_bp": 1e9,

    # side toggles
    "allow_longs": True,
    "allow_shorts": True,

    # structure guards
    "min_va_width_bp": 8.0,     # skip super-narrow value areas
    "min_dist_poc_bp": 6.0,     # avoid trading right on POC

}

# Convenience presets (optional)
MORE_TRADES_V2 = {
    "min_vol_bp": 0.0,
    "confirm_s": 1,
    "debounce_s": 3,
    "reentry_bps": 6.0,
    "imb_th": 0.02,
    "qflip_th": 0.0002,
    "avr_long": 0.51,
    "avr_short": 0.49,
    "pullback_bp": 0.0,
    "bo_band_min_bp": 1.0,
    "bo_band_max_bp": 25.0,
    "trend_poc_slope_min": 0.0,
    "book_only": True,
}

WINRATE_FOCUS = {
    "confirm_s": 1,
    "debounce_s": 4,
    "reentry_bps": 10.0,
    "bo_band_min_bp": 4.0,
    "bo_band_max_bp": 18.0,
    "outside_hold_s": 2,
    "imb_th": 0.03,
    "qflip_th": 0.0004,
    "avr_long": 0.51,
    "avr_short": 0.49,
    "trend_poc_slope_min": 0.0,
    "min_vol_bp": 0.0,
    "book_only": True,
    "delta_abs_min": 3.0,
    "vol_min_bp": 0.0,
    "vol_max_bp": 1e9,
}


# ---------- helpers ----------

def _ensure(df: pd.DataFrame, cols: list[str], fill=0.0) -> pd.DataFrame:
    for c in cols:
        if c not in df.columns:
            df[c] = fill
    return df

def _bps(abs_dist: pd.Series, ref: pd.Series) -> pd.Series:
    out = (abs_dist / ref) * 1e4
    return out.replace([np.inf, -np.inf], np.nan)

def _roll_mean(g: pd.core.groupby.SeriesGroupBy, w: int) -> pd.Series:
    return g.rolling(w).mean().reset_index(level=0, drop=True)

def _roll_sum(g: pd.core.groupby.SeriesGroupBy, w: int) -> pd.Series:
    return g.rolling(w).sum().reset_index(level=0, drop=True)

def _confirm(mask: pd.Series, n: int) -> pd.Series:
    """
    Require n consecutive True values in `mask`.
    - For n <= 1, returns mask (no confirmation).
    - For n >= 2, returns True only from the n-th bar of each True run onward.
    """
    if mask is None or len(mask) == 0:
        return pd.Series(False, index=getattr(mask, "index", None), dtype=bool)
    m = mask.fillna(False).astype(bool)
    if n is None or int(n) <= 1:
        return m
    n = int(n)
    run_ok = m.astype("int8").rolling(window=n, min_periods=n).sum().eq(n)
    return run_ok & m

def _with_debounce(sig: pd.Series, ts: pd.Series, debounce_s: int, reentry_bps: float,
                   mid: pd.Series) -> pd.Series:
    """
    Debounce signals per row order: after a non-zero emit, suppress flips for debounce_s
    and also require price to move by reentry_bps to accept opposite signal.
    """
    sig = sig.copy().astype(int)
    out = np.zeros(len(sig), dtype=int)
    last_emit_idx = -10**9
    last_dir = 0
    last_price = np.nan

    for i in range(len(sig)):
        s = int(sig.iat[i])
        if s == 0:
            out[i] = 0
            continue

        if last_dir == 0:
            out[i] = s
            last_dir = s
            last_emit_idx = i
            last_price = float(mid.iat[i]) if np.isfinite(mid.iat[i]) else last_price
            continue

        cool_ok = (i - last_emit_idx) >= debounce_s
        move_ok = True
        if np.isfinite(last_price) and np.isfinite(mid.iat[i]):
            move_ok = _bps(abs(float(mid.iat[i]) - last_price), pd.Series([float(mid.iat[i])]))\
                        .iat[0] >= reentry_bps

        if s == last_dir:
            out[i] = s
            last_emit_idx = i
            last_price = float(mid.iat[i]) if np.isfinite(mid.iat[i]) else last_price
        else:
            if cool_ok and move_ok:
                out[i] = s
                last_dir = s
                last_emit_idx = i
                last_price = float(mid.iat[i]) if np.isfinite(mid.iat[i]) else last_price
            else:
                out[i] = last_dir  # hold previous direction during debounce

    return pd.Series(out, index=sig.index, dtype="int8")


# ---------- core ----------

def _build_smoothed(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    g = df.groupby("symbol", group_keys=False)

    # Ensure required columns are present
    _ensure(df, [
        "midprice", "book_imb_pref", "queue_imb_top1", "d_queue_imb_1s",
        "avr_1s", "delta_1s", "tot_vol", "spread_bp", "val", "vah", "poc"
    ], fill=0.0)

    # fallbacks for existing rolling columns (use if present else compute)
    def pick(col_roll, source, W):
        if col_roll in df.columns:
            return df[col_roll]
        return _roll_mean(g[source], W).fillna(0.0)

    Wf = p["roll_fast_s"]
    Ws = p["roll_slow_s"]

    df["imb_mean_fast"]    = pick("book_imb_pref_mean_3s", "book_imb_pref", Wf)
    df["qimb_d_mean_fast"] = pick("d_queue_imb_mean_3s", "d_queue_imb_1s", Wf)
    df["avr_mean_slow"]    = pick("avr_mean_5s", "avr_1s", Ws)
    df["delta_sum_fast"]   = _roll_sum(g["delta_1s"], Wf).fillna(0.0)
    df["totvol_sum_fast"]  = _roll_sum(g["tot_vol"], Wf).fillna(0.0)

    # 3s / 5s midprice momentum (percent returns)
    dret = g["midprice"].pct_change().fillna(0.0)
    df["ret_3s"] = _roll_sum(dret, 3).fillna(0.0)
    df["ret_5s"] = _roll_sum(dret, 5).fillna(0.0)

    # POC slope over 60s (trend filter)
    poc_prev_60 = g["poc"].shift(60)
    df["poc_slope_60s"] = (df["poc"].astype(float) - poc_prev_60.astype(float)).fillna(0.0)

    # seconds outside VA (for breakout persistence)
    in_va = (df["midprice"] >= df["val"]) & (df["midprice"] <= df["vah"])
    df["secs_outside_va"] = (~in_va).groupby(df["symbol"]).cumsum() - \
                            (in_va.groupby(df["symbol"]).cumsum().where(in_va, 0))

    # tiny pullback after a push (in bps) – use 3s high/low envelope
    mid = df["midprice"]
    hi3 = g["midprice"].rolling(3).max().reset_index(level=0, drop=True)
    lo3 = g["midprice"].rolling(3).min().reset_index(level=0, drop=True)
    df["pullback_long_bp"]  = _bps((hi3 - mid).clip(lower=0), mid).fillna(0)
    df["pullback_short_bp"] = _bps((mid - lo3).clip(lower=0), mid).fillna(0)

    # 3s net-liquidity (if columns exist)
    for c in ["bid_net_liq_1s", "ask_net_liq_1s"]:
        if c not in df.columns:
            df[c] = 0.0
    df["bid_net_liq_sum_3s"] = _roll_sum(g["bid_net_liq_1s"], 3).fillna(0.0)
    df["ask_net_liq_sum_3s"] = _roll_sum(g["ask_net_liq_1s"], 3).fillna(0.0)

    # simple realized vol (bps) from 1s returns; fallback if mid_ret_std_* missing
    if "mid_ret_std_30s" in df.columns:
        df["vol_bp_30s"] = (df["mid_ret_std_30s"].abs().fillna(0.0) * 1e4)
    else:
        ret1 = g["midprice"].pct_change().fillna(0.0)
        df["vol_bp_30s"] = _roll_mean(ret1.abs(), 30) * 1e4

    # Value Area width (bps)
    va_width_bp = _bps((df["vah"] - df["val"]).abs(), df["midprice"]).fillna(0.0)
    df["va_width_bp"] = va_width_bp
    # distance to POC in bps (for structure guard)
    df["dist_poc_bp"] = _bps((df["midprice"] - df["poc"]).abs(), df["midprice"]).fillna(0.0)


    return df


def _sig_val_reject_v2(d: pd.DataFrame, p: dict) -> pd.Series:
    """
    Value-area rejection (no hard active-mask gating):
      - inside VA (between VAL/VAH)
      - near VAL/VAH (adaptive touch band)
      - optional micro-pullback
      - order-flow confirmation: imbalance OR queue-flip
      - optional trend filter via poc_slope_60s and p['trend_poc_slope_min']
    Returns a Series in {-1, 0, 1} aligned to d.index.
    """
    # --- adaptive proximity in bps (40..80) based on recent vol
    if "mid_ret_std_60s" in d.columns:
        touch_bp = np.clip(45.0 * (1 + d["mid_ret_std_60s"].fillna(0) * 1e3), 40, 80)
    else:
        touch_bp = float(p.get("val_touch_bp", 60.0))

    # distances to VAL/VAH (in bps)
    dist_val_bp = _bps((d["midprice"] - d["val"]).abs(), d["midprice"])
    dist_vah_bp = _bps((d["vah"] - d["midprice"]).abs(), d["midprice"])

    # inside value area, and near the corresponding boundary
    in_va    = (d["midprice"] >= d["val"]) & (d["midprice"] <= d["vah"])
    near_val = (d["val"] > 0) & (dist_val_bp <= touch_bp)
    near_vah = (d["vah"] > 0) & (dist_vah_bp <= touch_bp)

    # structure guards
    va_ok   = d.get("va_width_bp", 0).fillna(0) >= float(p.get("min_va_width_bp", 0.0))
    poc_ok  = d.get("dist_poc_bp", 0).fillna(0) >= float(p.get("min_dist_poc_bp", 0.0))


    # --- trend filter (optional)
    trend_min = float(p.get("trend_poc_slope_min", 0.0))
    poc_slope = d.get("poc_slope_60s", pd.Series(0.0, index=d.index)).astype(float)
    if trend_min <= 0:
        uptrend = downtrend = pd.Series(True, index=d.index)  # trend OFF
    else:
        uptrend   = poc_slope >  trend_min
        downtrend = poc_slope < -trend_min

    # --- micro pullback opposite the intended direction (optional)
    pb_th = float(p.get("pullback_bp", 0.0))
    if pb_th > 0:
        pullback_ok_long  = (d.get("pullback_long_bp", 0).fillna(0)  >= pb_th)
        pullback_ok_short = (d.get("pullback_short_bp", 0).fillna(0) >= pb_th)
    else:
        pullback_ok_long = pullback_ok_short = pd.Series(True, index=d.index)

    # --- order-flow confirmation: ANY of the two (imbalance OR queue flip)
    imb_th   = float(p.get("imb_th", 0.01))
    qflip_th = float(p.get("qflip_th", 0.00015))
    long_of_ok  = (d["imb_mean_fast"] >  imb_th) | (d["qimb_d_mean_fast"] >  qflip_th)
    short_of_ok = (d["imb_mean_fast"] < -imb_th) | (d["qimb_d_mean_fast"] < -qflip_th)

    # --- optional tape confirmation (when we are NOT book_only)
    use_trades = not p.get("book_only", False)
    if use_trades:
        tape_long_ok  = d["avr_mean_slow"] >= p.get("avr_long", 0.52)
        tape_short_ok = d["avr_mean_slow"] <= p.get("avr_short", 0.48)
    else:
        tape_long_ok = tape_short_ok = pd.Series(True, index=d.index)

    # Bias: ret_3s < 0 for long-at-VAL; ret_3s > 0 for short-at-VAH
    long_raw = (
        in_va & near_val & uptrend & va_ok & poc_ok &
        (d.get("ret_3s", 0) < 0) &
        pullback_ok_long & long_of_ok & tape_long_ok
    )
    short_raw = (
        in_va & near_vah & downtrend & va_ok & poc_ok &
        (d.get("ret_3s", 0) > 0) &
        pullback_ok_short & short_of_ok & tape_short_ok
    )


    sig = pd.Series(0, index=d.index, dtype="int8")
    sig[_confirm(long_raw,  int(p.get("confirm_s", 1)))] =  1
    sig[_confirm(short_raw, int(p.get("confirm_s", 1)))] = -1

    if not p.get("allow_longs", True):
        sig[sig ==  1] = 0
    if not p.get("allow_shorts", True):
        sig[sig == -1] = 0

    return sig

def _sig_breakout_v2(d: pd.DataFrame, p: dict) -> pd.Series:
    # --- asymmetric bands (shorts need deeper breaks) ---
    bmL  = float(p.get("bo_band_min_long_bp", 4.0))
    bxL  = float(p.get("bo_band_max_long_bp", p.get("bo_band_max_bp", 18.0)))
    bmS  = float(p.get("bo_band_min_short_bp", 10.0))
    bxS  = float(p.get("bo_band_max_short_bp", p.get("bo_band_max_bp", 20.0)))

    def _bps(abs_dist, ref): return (abs_dist / ref) * 1e4
    dist_above_vah = _bps((d["midprice"] - d["vah"]).clip(lower=0), d["midprice"])
    dist_below_val = _bps((d["val"] - d["midprice"]).clip(lower=0), d["midprice"])

    above_vah = (d["midprice"] > d["vah"]) & dist_above_vah.between(bmL, bxL)
    below_val = (d["midprice"] < d["val"]) & dist_below_val.between(bmS, bxS)

    # --- persistence outside VA (helps avoid peeks) ---
    holdL = int(p.get("outside_hold_long_s", p.get("outside_hold_s", 3)))
    holdS = int(p.get("outside_hold_short_s", p.get("outside_hold_s", 5)))
    out_ok_L = d.get("secs_outside_va", 0) >= holdL
    out_ok_S = d.get("secs_outside_va", 0) >= holdS

    # --- trend guardrails ---
    ret3  = d.get("ret_3s", 0)
    ret5  = d.get("ret_5s", 0)
    slope = d.get("poc_slope_60s", pd.Series(0.0, index=d.index)).astype(float)
    long_momo  = (ret3 >= 0) | (ret5 >= 0) | (slope > 0)
    short_momo = (ret3 < 0)  & (ret5 < 0)  & (slope <= 0)

    # --- Order-flow consensus (2-of-3) ---
    imb_th = float(p.get("imb_th", 0.03))
    dminL  = float(p.get("delta_abs_min_long", 2.0))
    dminS  = float(p.get("delta_abs_min_short", 10.0))
    imbL = d["imb_mean_fast"] >  imb_th
    imbS = d["imb_mean_fast"] < -imb_th
    dL   = d.get("delta_sum_fast", 0) >  dminL
    dS   = d.get("delta_sum_fast", 0) < -dminS
    liqL = d.get("ask_net_liq_sum_3s", 0) <= 0
    liqS = d.get("bid_net_liq_sum_3s", 0) <= 0

    votesL = (imbL.astype(int) + dL.astype(int) + liqL.astype(int)) >= int(p.get("of_votes_min_long", 2))
    votesS = dS & ((imbS.astype(int) + dS.astype(int) + liqS.astype(int)) >= int(p.get("of_votes_min_short", 2)))

    # --- structure guards ---
    va_ok  = d.get("va_width_bp", 0).fillna(0) >= float(p.get("min_va_width_bp", 0.0))
    poc_ok = d.get("dist_poc_bp", 0).fillna(0) >= float(p.get("min_dist_poc_bp", 0.0))

    # --- volatility filter ---
    vol_ok = d["vol_bp_30s"].between(float(p.get("vol_min_bp", 0.0)), float(p.get("vol_max_bp", 1e9)))

    # --- final conditions ---
    long_raw  = above_vah & out_ok_L & long_momo  & votesL & va_ok & poc_ok & vol_ok
    short_raw = below_val & out_ok_S & short_momo & votesS & va_ok & poc_ok & vol_ok

    sig = pd.Series(0, index=d.index, dtype="int8")
    sig[_confirm(long_raw,  int(p.get("confirm_s", 1)))] =  1
    sig[_confirm(short_raw, int(p.get("confirm_s", 1)))] = -1

    # side toggles
    if not p.get("allow_longs", True):
        sig[sig ==  1] = 0
    if not p.get("allow_shorts", True):
        sig[sig == -1] = 0

    return sig



def _adaptive_tp_sl(d: pd.DataFrame, p: dict) -> tuple[pd.Series, pd.Series]:
    # combine recent vol (bps) and value area width
    tp = p["tp_vol_mult"] * d["vol_bp_30s"] + p["tp_va_mult"] * d["va_width_bp"]
    sl = p["sl_vol_mult"] * d["vol_bp_30s"] + p["sl_va_mult"] * d["va_width_bp"]
    tp = tp.clip(lower=p["min_tp_bp"], upper=p["max_tp_bp"]).fillna(p["min_tp_bp"])
    sl = sl.clip(lower=p["min_sl_bp"], upper=p["max_sl_bp"]).fillna(p["min_sl_bp"])
    return tp.astype(float), sl.astype(float)


def build_signals_v2(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    Return df with new columns:
      - sig_v2 (final signal, int8 in {-1,0,1})
      - tp_bp, sl_bp (row-level overrides for the backtester, optional)
    """
    p = {**DEFAULT_V2, **(params or {})}

    # 1) Build smoothed/derived columns
    d = _build_smoothed(df.copy(), p)

    # 2) NO hard filter on spread or 'touch to align' – keep all rows alive

    # 3) Component signals
    sig_val   = _sig_val_reject_v2(d, p).astype("int16")
    sig_break = _sig_breakout_v2(d, p).astype("int16")

    # 4) Combine and squash to {-1,0,1}
    sig_raw = (sig_val + sig_break).clip(-1, 1).astype("int8")

    # 5) Debounce (distance + time)
    if p.get("debounce_s", 0) > 0:
        sig_debounced = _with_debounce(
            sig_raw, d["ts"],
            int(p["debounce_s"]),
            float(p.get("reentry_bps", 6.0)),
            d["midprice"]
        )
    else:
        sig_debounced = sig_raw

    # 6) Final signal (no extra confirmation here)
    sig_final = sig_debounced.astype("int8")

    # 7) Ensure a single column named 'sig_v2'
    if "sig_v2" in d.columns:
        d.drop(columns=["sig_v2"], inplace=True, errors="ignore")
    d["sig_v2"] = sig_final

    # 8) Provide default TP/SL per row (backtester accepts/overrides these)
    if "tp_bp" not in d.columns:
        d["tp_bp"] = p.get("tp_bp", 25.0)
    if "sl_bp" not in d.columns:
        d["sl_bp"] = p.get("sl_bp", 35.0)

    return d
