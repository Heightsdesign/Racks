"""
Enhanced 1-second L2 order book snapshots and microstructure features.

Inputs
------
data/raw/book_updates.parquet
    ts(ms), symbol, side('bid'/'ask'), price, qty, checksum

Outputs
-------
data/derived/book_snapshots_1s.parquet   # summary + rich features (1 row/sec/symbol)
data/derived/book_levels_1s.parquet      # (optional) per-level ladder long-form:
                                         #   ts, symbol, side, level, price, qty

Features (summary file)
-----------------------
- best_bid, best_ask, midprice, spread
- topK volume sums per side (K=1,3,5,10,20)
- imbalance measures:
    * book_imb_topK = (bid_vol_topK - ask_vol_topK) / (bid_vol_topK + ask_vol_topK)
    * queue_imb_top1 = (qty_bid0 - qty_ask0) / (qty_bid0 + qty_ask0)
- microprice = (ask_qty_top1*best_bid + bid_qty_top1*best_ask) / (bid_qty_top1 + ask_qty_top1)
- liquidity adds/pulls over last 1s:
    * bid_add_1s, bid_pull_1s, ask_add_1s, ask_pull_1s  (sum of positive/negative Δqty across topK prices)
- depth-weighted distance to mid (pressure proxy):
    * bid_dw_dist, ask_dw_dist  where distance = |price - mid|
- deltas of key features (1s change):
    * d_book_imb_1s, d_queue_imb_1s, d_spread
"""

import os
from decimal import Decimal
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


RAW_PATH = "data/raw/book_updates.parquet"
OUT_SUMMARY = "data/derived/book_snapshots_1s.parquet"
OUT_LADDER = "data/derived/book_levels_1s.parquet"

# Keep this many levels per side in state; and export topK feature buckets:
BOOK_DEPTH = 100
TOPK_BUCKETS = (1, 3, 5, 10, 20)
WRITE_LADDER = True  # set False to skip per-level export


class L2Book:
    """Minimal L2 book with Decimal precision and fast top-K extraction."""

    def __init__(self, depth: int):
        self.depth = depth
        self.bids: OrderedDict[Decimal, Decimal] = OrderedDict()
        self.asks: OrderedDict[Decimal, Decimal] = OrderedDict()

    def update(self, side: str, price: float, qty: float) -> None:
        p = Decimal(str(price))
        q = Decimal(str(qty))
        book = self.bids if side == "bid" else self.asks
        if q == 0:
            book.pop(p, None)
        else:
            book[p] = q
        self._truncate()

    def _truncate(self):
        # bids high->low, asks low->high
        self.bids = OrderedDict(sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[: self.depth])
        self.asks = OrderedDict(sorted(self.asks.items(), key=lambda x: x[0])[: self.depth])

    def top_levels(self, k: int):
        bids = list(sorted(self.bids.items(), key=lambda x: x[0], reverse=True))[:k]
        asks = list(sorted(self.asks.items(), key=lambda x: x[0]))[:k]
        return bids, asks

    def best_quotes(self):
        bids, asks = self.top_levels(1)
        bb = float(bids[0][0]) if bids else np.nan
        ba = float(asks[0][0]) if asks else np.nan
        qb = float(bids[0][1]) if bids else 0.0
        qa = float(asks[0][1]) if asks else 0.0
        return bb, ba, qb, qa

    def ladder_lists(self, k: int):
        """Return level-indexed arrays for export."""
        bids, asks = self.top_levels(k)
        b_px = [float(p) for p, _ in bids]
        b_q  = [float(q) for _, q in bids]
        a_px = [float(p) for p, _ in asks]
        a_q  = [float(q) for _, q in asks]
        return b_px, b_q, a_px, a_q


def _sum_qty(levels):
    return float(sum(q for _, q in levels)) if levels else 0.0


def _imb(b_sum, a_sum):
    tot = b_sum + a_sum
    return float((b_sum - a_sum) / tot) if tot > 0 else 0.0


def _liquidity_delta(prev_levels, cur_levels):
    """Compute adds/pulls across price ladder by matching on price (within exact price keys)."""
    prev_map = {float(p): float(q) for p, q in prev_levels}
    cur_map  = {float(p): float(q) for p, q in cur_levels}
    all_prices = set(prev_map) | set(cur_map)
    delta = {px: cur_map.get(px, 0.0) - prev_map.get(px, 0.0) for px in all_prices}
    adds = sum(d for d in delta.values() if d > 0)
    pulls = -sum(d for d in delta.values() if d < 0)
    return adds, pulls


def _depth_weighted_distance(levels, mid):
    """Sum(qty * |price-mid|)/sum(qty): how far liquidity sits from mid."""
    if not levels:
        return 0.0
    qty = np.array([float(q) for _, q in levels], dtype=float)
    prc = np.array([float(p) for p, _ in levels], dtype=float)
    if qty.sum() == 0:
        return 0.0
    return float((np.abs(prc - mid) * qty).sum() / qty.sum())


def build_snapshots_enhanced():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Missing {RAW_PATH}")

    print("Reading book updates…")
    table = pq.read_table(RAW_PATH)
    df = table.to_pandas()
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)

    symbols = df["symbol"].unique().tolist()
    books = {sym: L2Book(BOOK_DEPTH) for sym in symbols}

    last_emit_sec = {sym: None for sym in symbols}
    prev_levels = {sym: {"bids": [], "asks": []} for sym in symbols}  # to compute adds/pulls

    summary_rows = []
    ladder_rows = []  # long-form: one row per level

    # iterate updates in chronological order
    for _, row in df.iterrows():
        ts = row["ts"]
        sec = ts.floor("1s")
        sym = row["symbol"]
        books[sym].update(row["side"], row["price"], row["qty"])

        # emit once per second per symbol
        if last_emit_sec[sym] is None or sec > last_emit_sec[sym]:
            b_px, b_q, a_px, a_q = books[sym].ladder_lists(max(TOPK_BUCKETS))
            # need best quotes + queue sizes
            best_bid, best_ask, q_bid0, q_ask0 = books[sym].best_quotes()
            if np.isnan(best_bid) or np.isnan(best_ask):
                last_emit_sec[sym] = sec
                continue

            mid = (best_bid + best_ask) / 2.0
            spread = best_ask - best_bid

            # topK aggregates
            topk_metrics = {}
            for k in TOPK_BUCKETS:
                bids_k = list(zip(b_px[:k], b_q[:k]))
                asks_k = list(zip(a_px[:k], a_q[:k]))
                bsum = _sum_qty(bids_k)
                asum = _sum_qty(asks_k)
                topk_metrics[f"bid_vol_top{k}"] = bsum
                topk_metrics[f"ask_vol_top{k}"] = asum
                topk_metrics[f"book_imb_top{k}"] = _imb(bsum, asum)

            # queue imbalance at top1
            queue_imb = _imb(q_bid0, q_ask0)

            # liquidity adds/pulls vs previous sec (within top maxK)
            prev_bids = prev_levels[sym]["bids"]
            prev_asks = prev_levels[sym]["asks"]
            cur_bids = list(zip(b_px, b_q))
            cur_asks = list(zip(a_px, a_q))
            bid_add, bid_pull = _liquidity_delta(prev_bids, cur_bids)
            ask_add, ask_pull = _liquidity_delta(prev_asks, cur_asks)

            # depth-weighted distance (pressure proxy)
            bids_k = list(zip(b_px[:max(TOPK_BUCKETS)], b_q[:max(TOPK_BUCKETS)]))
            asks_k = list(zip(a_px[:max(TOPK_BUCKETS)], a_q[:max(TOPK_BUCKETS)]))
            bid_dw = _depth_weighted_distance(bids_k, mid)
            ask_dw = _depth_weighted_distance(asks_k, mid)

            # microprice from top1 queue sizes
            denom = (q_bid0 + q_ask0) if (q_bid0 + q_ask0) > 0 else np.nan
            microprice = ((q_ask0 * best_bid + q_bid0 * best_ask) / denom) if denom == denom else np.nan  # NaN-safe

            # summary row
            row_sum = {
                "ts": sec,
                "symbol": sym,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "midprice": mid,
                "spread": spread,
                "queue_bid0": q_bid0,
                "queue_ask0": q_ask0,
                "queue_imb_top1": queue_imb,
                "microprice": microprice,
                "bid_add_1s": float(bid_add),
                "bid_pull_1s": float(bid_pull),
                "ask_add_1s": float(ask_add),
                "ask_pull_1s": float(ask_pull),
                "bid_dw_dist": bid_dw,
                "ask_dw_dist": ask_dw,
            }
            row_sum.update(topk_metrics)
            summary_rows.append(row_sum)

            # per-level ladder (optional)
            if WRITE_LADDER:
                L = max(TOPK_BUCKETS)
                for lvl in range(L):
                    if lvl < len(b_px):
                        ladder_rows.append({
                            "ts": sec, "symbol": sym, "side": "bid",
                            "level": lvl, "price": b_px[lvl], "qty": b_q[lvl]
                        })
                    if lvl < len(a_px):
                        ladder_rows.append({
                            "ts": sec, "symbol": sym, "side": "ask",
                            "level": lvl, "price": a_px[lvl], "qty": a_q[lvl]
                        })

            # advance state
            prev_levels[sym]["bids"] = cur_bids
            prev_levels[sym]["asks"] = cur_asks
            last_emit_sec[sym] = sec

    # to DataFrames
    os.makedirs(os.path.dirname(OUT_SUMMARY), exist_ok=True)
    summary_df = pd.DataFrame(summary_rows).sort_values(["symbol", "ts"]).reset_index(drop=True)

    # add diffs of key features (1s deltas)
    for col in ["spread", "queue_imb_top1"] + [f"book_imb_top{k}" for k in TOPK_BUCKETS]:
        if col in summary_df.columns:
            summary_df[f"d_{col}_1s"] = summary_df.groupby("symbol")[col].diff().fillna(0.0)

    summary_df.to_parquet(OUT_SUMMARY, index=False)
    print(f"[OK] Saved {len(summary_df):,} summary rows → {OUT_SUMMARY}")

    if WRITE_LADDER and ladder_rows:
        ladder_df = pd.DataFrame(ladder_rows).sort_values(["symbol", "ts", "side", "level"]).reset_index(drop=True)
        ladder_df.to_parquet(OUT_LADDER, index=False)
        print(f"[OK] Saved {len(ladder_df):,} ladder rows → {OUT_LADDER}")


if __name__ == "__main__":
    build_snapshots_enhanced()
