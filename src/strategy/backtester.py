"""
Minimal event-driven backtester for 1s features & signals.

- Enters at next bar midprice when 'sig' flips from 0 to ±1.
- One position at a time. Reversals close and flip.
- Exit on TP/SL (in bps), time stop (seconds), or opposite signal.
- Fees (bps) and slippage (bps added to each side) included.

Reads:
  data/derived/features_merged_1s.parquet  (must include 'sig' column)

Produces:
  data/derived/backtest_trades.parquet
  data/derived/backtest_equity.parquet
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

FEATS_MERGED = "data/derived/features_merged_1s.parquet"
OUT_TRADES = "data/derived/backtest_trades.parquet"
OUT_EQUITY = "data/derived/backtest_equity.parquet"

DEFAULT_BT = {
    "tp_bp": 20.0,          # take-profit in bps
    "sl_bp": 30.0,          # stop-loss in bps
    "time_stop_s": 120,     # max holding seconds
    "fee_bp": 2.0,          # per side fee in bps
    "slip_bp": 1.0,         # per side slippage in bps
    "max_daily_loss_bp": 200.0,  # kill-switch per symbol per day relative to equity (bps)
    "initial_equity": 10_000.0,  # nominal equity for PnL calc
    "risk_fraction": 1.0,   # position notional fraction of equity
}

def _load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["symbol","ts"]).reset_index(drop=True)
    if "sig" not in df.columns:
        raise ValueError("features file must contain 'sig' column. Run signal builder first.")
    return df

def _bps_to_mult(bp: float) -> float:
    return bp / 1e4

def run_backtest(params: dict | None = None, feats_path: str = FEATS_MERGED):
    p = {**DEFAULT_BT, **(params or {})}
    df = _load(feats_path)

    trades = []
    equity_curves = []
    for sym, d in df.groupby("symbol"):
        
        d = d.copy().reset_index(drop=True)
        has_row_overrides = ("tp_bp" in d.columns) and ("sl_bp" in d.columns)
        tp_mult_g = _bps_to_mult(p["tp_bp"])
        sl_mult_g = _bps_to_mult(p["sl_bp"])


        equity = p["initial_equity"]
        equity_series = []
        pos_dir = 0  # -1, 0, 1
        entry_idx = None
        entry_px = None
        day_start_equity = equity
        day = None

        fee_mult = _bps_to_mult(p["fee_bp"])
        slip_mult = _bps_to_mult(p["slip_bp"])
        # global defaults
        tp_mult_g = _bps_to_mult(p["tp_bp"])
        sl_mult_g = _bps_to_mult(p["sl_bp"])
        has_row_overrides = ("tp_bp" in d.columns) and ("sl_bp" in d.columns)


        for i in range(len(d)-1):  # enter at next second
            row = d.iloc[i]
            nxt = d.iloc[i+1]
            cur_day = row["ts"].date()

            # daily kill-switch
            if day is None:
                day = cur_day
                day_start_equity = equity
            if cur_day != day:
                day = cur_day
                day_start_equity = equity
            if (equity - day_start_equity) / day_start_equity <= -_bps_to_mult(p["max_daily_loss_bp"]):
                sig = 0
            else:
                sig = int(row["sig"])

            price_enter = float(nxt["midprice"])
            if not np.isfinite(price_enter) or price_enter <= 0:
                equity_series.append({"ts": row["ts"], "symbol": sym, "equity": equity})
                continue

            # per-row adaptive overrides
            if has_row_overrides:
                tp_mult = _bps_to_mult(float(nxt.get("tp_bp", p["tp_bp"])))
                sl_mult = _bps_to_mult(float(nxt.get("sl_bp", p["sl_bp"])))
            else:
                tp_mult = tp_mult_g
                sl_mult = sl_mult_g

           # exits with breakeven + trailing + micro-gain lock
            if pos_dir != 0:
                # live R multiple at current row
                r = (row["midprice"] / entry_px - 1.0) * pos_dir if entry_px else 0.0

                # --- micro-gain lock ---
                # if small profit (20–30% of TP) and next bar has no signal, take the scalp
                if 0.2 * tp_mult <= r < 0.3 * tp_mult and int(nxt.get("sig", 0)) == 0:
                    exit_reason = "micro_gain"
                    exit_px = float(row["midprice"])  # exit at current row midprice (no extra slip)
                    gross_r = (exit_px / entry_px - 1.0) * pos_dir
                    net_r = gross_r - 2 * fee_mult
                    pnl = equity * p["risk_fraction"] * net_r
                    equity += pnl
                    trades.append({
                        "symbol": sym,
                        "entry_idx": int(entry_idx),
                        "exit_idx": int(i),
                        "entry_time": d.iloc[entry_idx]["ts"],
                        "exit_time": row["ts"],
                        "side": "long" if pos_dir > 0 else "short",
                        "entry_px": float(entry_px),
                        "exit_px": float(exit_px),
                        "gross_r": float(gross_r),
                        "net_r": float(net_r),
                        "pnl": float(pnl),
                        "reason": exit_reason,
                    })
                    pos_dir = 0
                    entry_idx = None
                    entry_px = None
                    # after closing, continue to next row without evaluating other exits
                    equity_series.append({"ts": row["ts"], "symbol": sym, "equity": equity})
                    continue

                # --- breakeven after 0.8R ---
                be_rr = 0.8
                eff_sl_mult = sl_mult
                if r >= be_rr * tp_mult:
                    eff_sl_mult = 0.0  # move stop to BE

                # --- trailing: 0.5 × recent vol ---
                vol_bp = float(row.get("vol_bp_30s", 0.0))
                trail_mult = 0.5 * _bps_to_mult(vol_bp)

                if pos_dir > 0:
                    dyn_stop = max(entry_px * (1 - eff_sl_mult), row["midprice"] * (1 - trail_mult))
                    hit_trail = (nxt["midprice"] < dyn_stop)
                else:
                    dyn_stop = min(entry_px * (1 + eff_sl_mult), row["midprice"] * (1 + trail_mult))
                    hit_trail = (nxt["midprice"] > dyn_stop)

                hit_tp = r >= tp_mult
                hit_sl = r <= -eff_sl_mult
                time_held = (row["ts"] - d.iloc[entry_idx]["ts"]).total_seconds()
                time_exit = time_held >= p["time_stop_s"]
                flip = (sig == -pos_dir and nxt["sig"] == -pos_dir)

                if hit_tp or hit_sl or time_exit or flip or hit_trail:
                    if hit_tp:
                        exit_reason = "tp"
                    elif hit_sl:
                        exit_reason = "sl"
                    elif hit_trail:
                        exit_reason = "trail"
                    elif flip:
                        exit_reason = "flip"
                    else:
                        exit_reason = "time"

                    # execute at next bar, include slippage
                    exit_px = float(price_enter * (1 - pos_dir * slip_mult))
                    gross_r = (exit_px / entry_px - 1.0) * pos_dir
                    net_r = gross_r - 2 * fee_mult
                    pnl = equity * p["risk_fraction"] * net_r
                    equity += pnl

                    trades.append({
                        "symbol": sym,
                        "entry_idx": int(entry_idx),
                        "exit_idx": int(i + 1),
                        "entry_time": d.iloc[entry_idx]["ts"],
                        "exit_time": nxt["ts"],
                        "side": "long" if pos_dir > 0 else "short",
                        "entry_px": float(entry_px),
                        "exit_px": float(exit_px),
                        "gross_r": float(gross_r),
                        "net_r": float(net_r),
                        "pnl": float(pnl),
                        "reason": exit_reason,
                    })
                    pos_dir = 0
                    entry_idx = None
                    entry_px = None

            # entries
            if pos_dir == 0 and sig != 0:
                pos_dir = sig
                entry_idx = i+1
                entry_px = price_enter * (1 + pos_dir * slip_mult)

            equity_series.append({"ts": row["ts"], "symbol": sym, "equity": equity})

        equity_curves.append(pd.DataFrame(equity_series))

    os.makedirs("data/derived", exist_ok=True)
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df.to_parquet(OUT_TRADES, index=False)
    equity_df = pd.concat(equity_curves, ignore_index=True) if equity_curves else pd.DataFrame()
    if not equity_df.empty:
        equity_df.to_parquet(OUT_EQUITY, index=False)

    summary = {}
    if not trades_df.empty:
        summary = {
            "trades": len(trades_df),
            "winrate": float((trades_df["net_r"] > 0).mean()),
            "avgR": float(trades_df["net_r"].mean()),
            "medianR": float(trades_df["net_r"].median()),
            "grossPnl": float(trades_df["pnl"].sum())
        }
    return trades_df, equity_df, summary

if __name__ == "__main__":
    trades_df, equity_df, summary = run_backtest()
    print("Summary:", summary if summary else "No trades.")
