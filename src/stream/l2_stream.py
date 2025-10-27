"""
Stream Kraken order book (L2) and trades via WebSocket.
Writes parquet files to data/raw/.
"""

import asyncio
import json
import os
import time
import zlib
from decimal import Decimal
from collections import OrderedDict

import pyarrow as pa
import pyarrow.parquet as pq
import websockets


# ------------ CONFIG ------------
WS_URL = "wss://ws.kraken.com/v2"
SYMBOLS = ["BTC/USD"]
BOOK_DEPTH = 100
FLUSH_INTERVAL = 5       # seconds
PARQUET_DIR = "data/raw"
os.makedirs(PARQUET_DIR, exist_ok=True)


# ------------ PARQUET SCHEMAS ------------
TRADES_SCHEMA = pa.schema([
    ("ts", pa.timestamp("ms")),
    ("symbol", pa.string()),
    ("side", pa.string()),
    ("price", pa.float64()),
    ("qty", pa.float64()),
])

BOOKUPD_SCHEMA = pa.schema([
    ("ts", pa.timestamp("ms")),
    ("symbol", pa.string()),
    ("side", pa.string()),  # bid / ask
    ("price", pa.float64()),
    ("qty", pa.float64()),  # 0 = removed
    ("checksum", pa.uint32()),
])


# ------------ UTILITIES ------------
def _to_ms(ts: str | None):
    from datetime import datetime, timezone
    if not ts:
        return int(time.time() * 1000)
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)

def _append_parquet(buf, path, schema):
    if not buf:
        return
    table = pa.Table.from_pylist(buf, schema=schema)

    # Ensure we write to a *directory* dataset every time.
    # If a regular file exists from a previous run, remove it first.
    if os.path.isfile(path):
        os.remove(path)
    os.makedirs(path, exist_ok=True)

    # Append to the dataset directory
    pq.write_to_dataset(table, root_path=path)


# ------------ ORDER BOOK CLASS ------------
class L2Book:
    """Maintain and verify Kraken L2 order book."""

    def __init__(self, depth):
        self.depth = depth
        self.bids = OrderedDict()
        self.asks = OrderedDict()

    def apply_snapshot(self, bids, asks):
        self.bids.clear()
        self.asks.clear()
        for b in bids:
            p, q = Decimal(str(b["price"])), Decimal(str(b["qty"]))
            if q > 0:
                self.bids[p] = q
        for a in asks:
            p, q = Decimal(str(a["price"])), Decimal(str(a["qty"]))
            if q > 0:
                self.asks[p] = q
        self._truncate()

    def apply_update(self, side, updates):
        book = self.bids if side == "bids" else self.asks
        for u in updates:
            p, q = Decimal(str(u["price"])), Decimal(str(u["qty"]))
            if q == 0:
                book.pop(p, None)
            else:
                book[p] = q
        self._truncate()

    def _truncate(self):
        for attr, rev in (("bids", True), ("asks", False)):
            book = getattr(self, attr)
            items = sorted(book.items(), key=lambda x: x[0], reverse=rev)[:self.depth]
            setattr(self, attr, OrderedDict(items))

    def checksum(self):
        """Compute CRC32 checksum per Kraken spec."""
        def fmt(p, q):
            return str(p).replace(".", "").lstrip("0") + str(q).replace(".", "").lstrip("0")
        asks10 = sorted(self.asks.items(), key=lambda x: x[0])[:10]
        bids10 = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[:10]
        s = "".join(fmt(p, q) for p, q in asks10) + "".join(fmt(p, q) for p, q in bids10)
        return zlib.crc32(s.encode("ascii")) & 0xffffffff


# ------------ MAIN STREAM ------------
async def stream_data():
    trades_buf, book_buf = [], []
    last_flush = time.time()
    books = {sym: L2Book(BOOK_DEPTH) for sym in SYMBOLS}

    subs = [
        {"method": "subscribe", "params": {"channel": "book", "symbol": SYMBOLS, "depth": BOOK_DEPTH}},
        {"method": "subscribe", "params": {"channel": "trade", "symbol": SYMBOLS}},
    ]

    async with websockets.connect(WS_URL, ping_interval=20, ping_timeout=20, max_size=None) as ws:
        for s in subs:
            await ws.send(json.dumps(s))
        print("Subscribed to Kraken WebSocket.")

        async for raw in ws:
            msg = json.loads(raw, parse_float=Decimal)
            ch = msg.get("channel")
            typ = msg.get("type")
            data = msg.get("data", [])

            # ---- BOOK ----
            if ch == "book" and data:
                obj = data[0]
                sym = obj["symbol"]
                b = books[sym]
                if typ == "snapshot":
                    b.apply_snapshot(obj["bids"], obj["asks"])
                elif typ == "update":
                    if "bids" in obj:
                        b.apply_update("bids", obj["bids"])
                    if "asks" in obj:
                        b.apply_update("asks", obj["asks"])
                recv_cs = int(obj.get("checksum", 0))
                if recv_cs and recv_cs != b.checksum():
                    print(f"[WARN] {sym} checksum mismatch.")
                ts = _to_ms(obj.get("timestamp"))
                for side, lvls in (("bid", obj.get("bids", [])), ("ask", obj.get("asks", []))):
                    for lvl in lvls:
                        book_buf.append({
                            "ts": ts, "symbol": sym,
                            "side": side,
                            "price": float(lvl["price"]),
                            "qty": float(lvl["qty"]),
                            "checksum": recv_cs
                        })

            # ---- TRADES ----
            if ch == "trade" and data:
                for t in data:
                    trades_buf.append({
                        "ts": _to_ms(t["timestamp"]),
                        "symbol": t["symbol"],
                        "side": t["side"],
                        "price": float(t["price"]),
                        "qty": float(t["qty"]),
                    })

            # ---- FLUSH ----
            if time.time() - last_flush >= FLUSH_INTERVAL:
                if trades_buf:
                    _append_parquet(trades_buf, os.path.join(PARQUET_DIR, "trades.parquet"), TRADES_SCHEMA)
                    trades_buf.clear()
                if book_buf:
                    _append_parquet(book_buf, os.path.join(PARQUET_DIR, "book_updates.parquet"), BOOKUPD_SCHEMA)
                    book_buf.clear()
                last_flush = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] Data flushed to parquet.")

if __name__ == "__main__":
    try:
        asyncio.run(stream_data())
    except KeyboardInterrupt:
        print("Stopped by user.")
