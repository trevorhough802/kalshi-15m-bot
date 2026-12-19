"""Streaming feeds.

KalshiWS (needs an API key, any scope; market data only needs `read`):
  * orderbook_delta         -> live local order book per market (real-time, not conflated)
  * cfbenchmarks_value_5hz  -> the settlement index itself (BRTI etc.), up to 5 ticks/s
  * cfbenchmarks_value      -> 1/s, carries the exchange-computed running average for the
                               quarter-hour settlement minute (last_60s_windowed_average_15min)

CoinbaseWS (no key): Coinbase ticker as a spot proxy for paper trading without a Kalshi key.

Both call `on_update(series)` after every message that changes that series' state.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections import deque
from typing import Callable

import websockets

from .book import OrderBook
from . import clock

log = logging.getLogger("feeds")

COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"


class SpotState:
    def __init__(self):
        self.value: float | None = None
        self.ts = 0.0                  # local receive time
        self.source_ts = 0.0           # upstream timestamp (index / exchange)
        self.final_avg: float | None = None   # exchange's running settlement-minute average
        self.final_n = 0
        self.final_end_ts = 0.0
        self.samples: deque[tuple[float, float]] = deque(maxlen=3000)
        self.secs: deque[tuple[int, float]] = deque(maxlen=1200)   # one point per second, 20 min

    def set(self, value: float, source_ts: float | None = None) -> None:
        self.value = value
        self.ts = clock.now()
        self.source_ts = source_ts or self.ts
        self.samples.append((self.ts, value))
        sec = int(self.ts)
        if self.secs and self.secs[-1][0] == sec:
            self.secs[-1] = (sec, value)
        else:
            self.secs.append((sec, value))

    def price_at(self, ts: float, tol_s: float = 30.0) -> float | None:
        """Last per-second price at or before `ts`, if it is no more than tol_s older than ts."""
        for sec, p in reversed(self.secs):
            if sec <= ts:
                return p if ts - sec <= tol_s else None
        return None

    def average_since(self, t0: float) -> tuple[float | None, float | None]:
        """(mean of samples since t0, timestamp of the first one)."""
        pts = [(t, p) for (t, p) in self.samples if t >= t0]
        if not pts:
            return None, None
        return sum(p for _, p in pts) / len(pts), pts[0][0]


async def _backoff(attempt: int) -> None:
    await asyncio.sleep(min(30.0, 0.5 * 2 ** attempt) * (0.5 + random.random()))


class KalshiWS:
    def __init__(self, client, index_ids: dict[str, str], spots: dict[str, SpotState],
                 books: dict[str, OrderBook], ticker_series: dict[str, str],
                 on_update: Callable[[str], None], url: str | None = None):
        self.client = client
        self.url = url or client.ws_url
        self.index_ids = index_ids                      # series -> CF index id
        self.index_series = {v: k for k, v in index_ids.items()}
        self.spots = spots
        self.books = books                              # ticker -> OrderBook
        self.ticker_series = ticker_series              # ticker -> series
        self.on_update = on_update
        self.ws = None
        self.connected = asyncio.Event()
        self._id = 0
        self._ob_sid: int | None = None
        self._last_seq: dict[int, int] = {}
        self.msgs = 0

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    async def _send(self, cmd: dict) -> None:
        if self.ws is not None:
            await self.ws.send(json.dumps(cmd))

    async def add_markets(self, tickers: list[str]) -> None:
        for t in tickers:
            self.books.setdefault(t, OrderBook(t))
        if self.ws is not None and tickers:
            # A repeated subscribe on orderbook_delta adds markets to the existing sid.
            await self._send({"id": self._next_id(), "cmd": "subscribe", "params": {
                "channels": ["orderbook_delta"], "market_tickers": tickers,
                "use_yes_price": True}})

    async def _resnapshot(self) -> None:
        if self._ob_sid is None:
            return
        tickers = list(self.books)
        for b in self.books.values():
            b.ready = False
        await self._send({"id": self._next_id(), "cmd": "update_subscription", "params": {
            "sids": [self._ob_sid], "action": "get_snapshot", "market_tickers": tickers}})

    async def run(self) -> None:
        attempt = 0
        while True:
            try:
                async with websockets.connect(self.url, additional_headers=self.client.ws_headers(),
                                              ping_interval=20, max_size=None,
                                              open_timeout=10) as ws:
                    self.ws = ws
                    attempt = 0
                    self._ob_sid = None
                    self._last_seq.clear()
                    for b in self.books.values():
                        b.ready = False
                    ids = list(self.index_ids.values())
                    await self._send({"id": self._next_id(), "cmd": "subscribe", "params": {
                        "channels": ["cfbenchmarks_value_5hz"], "index_ids": ids}})
                    await self._send({"id": self._next_id(), "cmd": "subscribe", "params": {
                        "channels": ["cfbenchmarks_value"], "index_ids": ids}})
                    if self.books:
                        await self.add_markets(list(self.books))
                    self.connected.set()
                    log.warning("Kalshi WebSocket connected (%s)", self.url)
                    async for raw in ws:
                        self._handle(json.loads(raw))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network errors, handshake rejections, bad frames
                log.error("Kalshi WebSocket: %s: %s", type(e).__name__, e)
            finally:
                self.ws = None
                self.connected.clear()
            await _backoff(attempt)
            attempt += 1

    def _handle(self, d: dict) -> None:
        self.msgs += 1
        typ = d.get("type")
        msg = d.get("msg") or {}
        sid, seq = d.get("sid"), d.get("seq")
        if sid is not None and seq is not None:
            last = self._last_seq.get(sid)
            self._last_seq[sid] = seq
            if last is not None and seq != last + 1 and sid == self._ob_sid:
                log.warning("orderbook seq gap (%s -> %s); requesting snapshots", last, seq)
                asyncio.ensure_future(self._resnapshot())

        if typ == "cfbenchmarks_value_5hz":
            series = self.index_series.get(msg.get("index_id"))
            if series:
                self.spots[series].set(float(msg["value_usd"]), msg.get("source_ts_ms", 0) / 1000)
                self.on_update(series)
        elif typ == "cfbenchmarks_value":
            series = self.index_series.get(msg.get("index_id"))
            if not series:
                return
            sp = self.spots[series]
            fin = msg.get("last_60s_windowed_average_15min")
            if fin:
                sp.final_avg = float(fin["value"])
                sp.final_n = int(fin.get("window_size", 0))
                sp.final_end_ts = fin.get("window_end_ts_exclusive", 0) / 1000
            if clock.now() - sp.ts > 2.0:  # 5 Hz feed quiet: fall back to the 1 Hz value
                try:
                    v = float(json.loads(msg["data"])["value"])
                    sp.set(v, msg.get("received_at", 0) / 1000)
                except (KeyError, ValueError, TypeError):
                    pass
            self.on_update(series)
        elif typ in ("orderbook_snapshot", "orderbook_delta"):
            t = msg.get("market_ticker")
            book = self.books.get(t)
            if book is None:
                return
            if typ == "orderbook_snapshot":
                book.apply_snapshot(msg)
            elif book.ready:
                book.apply_delta(msg)
            series = self.ticker_series.get(t)
            if series:
                self.on_update(series)
        elif typ == "subscribed":
            if msg.get("channel") == "orderbook_delta":
                self._ob_sid = msg.get("sid")
            log.info("subscribed %s sid=%s", msg.get("channel"), msg.get("sid"))
        elif typ == "error":
            log.error("Kalshi WS error %s: %s", msg.get("code"), msg.get("msg"))


class CoinbaseWS:
    def __init__(self, products: dict[str, str], spots: dict[str, SpotState],
                 on_update: Callable[[str], None], url: str = COINBASE_WS):
        self.products = products                     # series -> product id
        self.product_series = {v: k for k, v in products.items()}
        self.spots = spots
        self.on_update = on_update
        self.url = url

    async def run(self) -> None:
        attempt = 0
        while True:
            try:
                async with websockets.connect(self.url, ping_interval=20, max_size=None,
                                              open_timeout=10) as ws:
                    attempt = 0
                    await ws.send(json.dumps({"type": "subscribe",
                                              "product_ids": list(self.products.values()),
                                              "channels": ["ticker"]}))
                    log.warning("Coinbase WebSocket connected")
                    async for raw in ws:
                        d = json.loads(raw)
                        if d.get("type") != "ticker":
                            continue
                        series = self.product_series.get(d.get("product_id"))
                        if not series:
                            continue
                        try:
                            mid = (float(d["best_bid"]) + float(d["best_ask"])) / 2
                        except (KeyError, ValueError, TypeError):
                            mid = float(d["price"])
                        self.spots[series].set(mid)
                        self.on_update(series)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.error("Coinbase WebSocket: %s: %s", type(e).__name__, e)
            await _backoff(attempt)
            attempt += 1
