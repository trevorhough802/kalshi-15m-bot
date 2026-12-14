"""WebSocket feed tests. Message shapes are the examples from Kalshi's AsyncAPI docs."""
import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import websockets  # noqa: E402
from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402

from kalshi_bot.book import OrderBook  # noqa: E402
from kalshi_bot.bot import Bot  # noqa: E402
from kalshi_bot.config import Config  # noqa: E402
from kalshi_bot.feeds import KalshiWS, SpotState  # noqa: E402
from kalshi_bot.ledger import Ledger  # noqa: E402

SNAPSHOT = {"type": "orderbook_snapshot", "sid": 2, "seq": 1, "msg": {
    "market_ticker": "T", "clock": 1,
    "yes_dollars_fp": [["0.0800", "300.00"], ["0.2200", "333.00"]],
    "no_dollars_fp": [["0.5400", "20.00"], ["0.5600", "146.00"]]}}


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


class BookTests(unittest.TestCase):
    def test_snapshot_and_delta(self):
        b = OrderBook("T")
        b.apply_snapshot(SNAPSHOT["msg"])
        self.assertEqual(b.top(), (0.22, 333.0, 0.54, 20.0))
        b.apply_delta({"side": "yes", "price_dollars": "0.2200", "delta_fp": "-333.00"})
        self.assertEqual(b.top()[0], 0.08)
        b.apply_delta({"side": "no", "price_dollars": "0.5000", "delta_fp": "5.00"})
        self.assertEqual(b.top()[2:], (0.50, 5.0))
        self.assertFalse(b.crossed())


class HandlerTests(unittest.TestCase):
    def setUp(self):
        self.updates = []
        self.spots = {"KXBTC15M": SpotState()}
        self.books = {"T": OrderBook("T")}

        class C:
            ws_url = "wss://x"

        self.ws = KalshiWS(C(), {"KXBTC15M": "BRTI"}, self.spots, self.books,
                           {"T": "KXBTC15M"}, self.updates.append)

    def test_cfb_5hz(self):
        self.ws._handle({"type": "cfbenchmarks_value_5hz", "sid": 1, "seq": 1, "msg": {
            "index_id": "BRTI", "value_usd": "68000.12000000", "source_ts_ms": 1710000000323}})
        self.assertEqual(self.spots["KXBTC15M"].value, 68000.12)
        self.assertEqual(self.updates, ["KXBTC15M"])

    def test_cfb_final_minute_average(self):
        self.ws._handle({"type": "cfbenchmarks_value", "sid": 3, "seq": 1, "msg": {
            "index_id": "BRTI", "received_at": 1710000000123,
            "data": "{\"type\":\"value\",\"id\":\"BRTI\",\"time\":1710000000123,\"value\":\"68000.12\"}",
            "avg_60s_data": {"value": "68000.12000000", "window_size": 3},
            "last_60s_windowed_average_15min": {"value": "68000.23000000", "window_size": 14,
                                                "window_end_ts_exclusive": 1710000000123}}})
        sp = self.spots["KXBTC15M"]
        self.assertEqual((sp.final_avg, sp.final_n), (68000.23, 14))
        self.assertEqual(sp.value, 68000.12)  # 5 Hz quiet, so the 1 Hz value is used

    def test_orderbook_messages(self):
        self.ws._handle(SNAPSHOT)
        self.ws._handle({"type": "orderbook_delta", "sid": 2, "seq": 2, "msg": {
            "market_ticker": "T", "price_dollars": "0.5400", "delta_fp": "-20.00", "side": "no"}})
        self.assertEqual(self.books["T"].top()[2:], (0.56, 146.0))


class EndToEndTests(unittest.TestCase):
    """Bot against a local mock of Kalshi's WebSocket: handshake auth, subscribe, book, index, trade."""

    def test_paper_trade_from_ws_feed(self):
        asyncio.run(self._run())

    async def _run(self):
        seen = {"headers": None, "subs": []}
        now = time.time()

        async def ticks(ws):
            for i in range(10):
                await ws.send(json.dumps({"type": "cfbenchmarks_value_5hz", "sid": 1, "seq": i + 1,
                                          "msg": {"index_id": "BRTI", "value_usd": "101.0",
                                                  "source_ts_ms": int(time.time() * 1000)}}))
                await asyncio.sleep(0.2)

        async def handler(ws):
            seen["headers"] = dict(ws.request.headers)
            tasks = []
            async for raw in ws:
                cmd = json.loads(raw)
                seen["subs"].append(cmd)
                ch = cmd["params"]["channels"][0]
                await ws.send(json.dumps({"type": "subscribed", "id": cmd["id"],
                                          "msg": {"channel": ch, "sid": len(seen["subs"])}}))
                if ch == "orderbook_delta":
                    snap = json.loads(json.dumps(SNAPSHOT))
                    snap["msg"]["market_ticker"] = cmd["params"]["market_tickers"][0]
                    snap["msg"]["yes_dollars_fp"].append(["0.5200", "50.00"])  # 2c spread
                    await ws.send(json.dumps(snap))
                if ch == "cfbenchmarks_value_5hz":
                    tasks.append(asyncio.ensure_future(ticks(ws)))

        with tempfile.TemporaryDirectory() as d:
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            kp = os.path.join(d, "k.pem")
            with open(kp, "wb") as fh:
                fh.write(key.private_bytes(serialization.Encoding.PEM,
                                           serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
            async with websockets.serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                cfg = Config(key_id="kid", private_key_path=kp, series={"KXBTC15M": "BTC-USD"},
                             db_path=os.path.join(d, "t.db"), ws_url=f"ws://127.0.0.1:{port}")
                bot = Bot(cfg)
                market = {"ticker": "KXBTC15M-TEST", "status": "active", "open_time": iso(now - 300),
                          "close_time": iso(now + 300), "floor_strike": 100.0,
                          "yes_bid_dollars": "0.22", "yes_ask_dollars": "0.54"}
                bot.kalshi.open_markets = lambda s: [market]
                for st in bot.states.values():
                    st.vol.refresh = lambda: 1e-4
                    st.vol.sigma = 1e-4
                await bot.run_async(duration_s=2.5)
                led = Ledger(cfg.db_path)
                rows = led.db.execute("SELECT ticker, buy_yes, count, price FROM trades").fetchall()
                led.db.close()

        self.assertIn("KALSHI-ACCESS-SIGNATURE", {k.upper() for k in seen["headers"]})
        channels = [c["params"]["channels"][0] for c in seen["subs"]]
        self.assertEqual(set(channels), {"cfbenchmarks_value_5hz", "cfbenchmarks_value", "orderbook_delta"})
        ob = next(c for c in seen["subs"] if c["params"]["channels"] == ["orderbook_delta"])
        self.assertTrue(ob["params"]["use_yes_price"])
        self.assertEqual(len(rows), 1)
        ticker, buy_yes, count, price = rows[0]
        self.assertEqual((ticker, buy_yes, price), ("KXBTC15M-TEST", 1, 0.54))
        self.assertTrue(0 < count <= 20)  # capped by the 20 contracts offered at 0.54


if __name__ == "__main__":
    unittest.main()
