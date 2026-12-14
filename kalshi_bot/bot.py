"""Event-driven bot: feed update -> model -> signal -> risk -> execute. Settles in the background."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time

import requests

from .book import OrderBook
from .client import KalshiClient, KalshiError
from .config import CF_INDEX, Config
from .feeds import CoinbaseWS, KalshiWS, SpotState
from .ledger import Ledger, utc_day_start
from .model import AVG_WINDOW_S, prob_yes, taker_fee
from .spot import VolEstimator
from .strategy import Quote, Signal, evaluate

log = logging.getLogger("bot")


class SeriesState:
    def __init__(self, series: str, product: str):
        self.series = series
        self.product = product
        self.ticker: str | None = None
        self.open_ts = 0.0
        self.close_ts = 0.0
        self.strike: float | None = None
        self.rest_quote: Quote | None = None
        self.rest_quote_ts = 0.0
        self.last_refresh = 0.0
        self.spot = SpotState()
        self.vol = VolEstimator(product)
        self.wake = asyncio.Event()
        self.last_eval = 0.0
        self.last_status_log = 0.0
        self.last_snapshot: dict[str, float] = {}
        self.view: dict = {"reason": "Starting...", "kind": "wait"}


class Bot:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.mode == "live" and not (cfg.key_id and cfg.private_key_path):
            raise SystemExit("Live mode needs KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH.")
        self.kalshi = KalshiClient(cfg.env, cfg.key_id, cfg.private_key_path)
        if cfg.feed == "kalshi" and not self.kalshi.authenticated:
            raise SystemExit("--feed kalshi needs an API key (Kalshi's WebSocket requires auth).")
        self.use_kalshi_ws = cfg.feed == "kalshi" or (cfg.feed == "auto" and self.kalshi.authenticated)
        self.ledger = Ledger(cfg.db_path)
        self.states = {s: SeriesState(s, p) for s, p in cfg.series.items()}
        self.books: dict[str, OrderBook] = {}
        self.ticker_series: dict[str, str] = {}
        self.ws: KalshiWS | None = None
        self._balance: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        # trades on Kalshi's demo exchange are kept apart from real-money ones
        self.ledger_mode = "demo" if cfg.mode == "live" and cfg.env == "demo" else cfg.mode

    # ------------------------------------------------------------- plumbing
    def on_update(self, series: str) -> None:
        st = self.states.get(series)
        if st:
            st.wake.set()

    def bankroll(self) -> float:
        if self.cfg.mode == "paper":
            return (self.cfg.paper_bankroll + self.ledger.total_realized("paper")
                    - self.ledger.open_cost("paper"))
        return self._balance or 0.0

    # --------------------------------------------------------- market data
    def current_quote(self, st: SeriesState) -> tuple[Quote | None, str]:
        if not st.ticker:
            return None, "no active window"
        if self.use_kalshi_ws:
            book = self.books.get(st.ticker)
            if book is None or not book.ready:
                return None, "waiting for order book snapshot"
            if book.crossed():
                return None, "local book crossed (resyncing)"
            bid, bid_sz, ask, ask_sz = book.top()
            return Quote(st.ticker, st.open_ts, st.close_ts, st.strike, bid, ask, bid_sz, ask_sz), "ok"
        q = st.rest_quote
        if q is None or q.ticker != st.ticker or time.time() - st.rest_quote_ts > self.cfg.max_quote_age_s:
            return None, "stale REST quote"
        return q, "ok"

    async def refresh_markets(self) -> None:
        """Find each series' active window via REST. In no-key mode this is also the quote feed."""
        cfg = self.cfg
        while True:
            now = time.time()
            for st in self.states.values():
                need = (st.ticker is None or now >= st.close_ts or st.strike is None
                        or not self.use_kalshi_ws
                        or now - st.last_refresh >= cfg.market_refresh_s)
                if not need:
                    continue
                try:
                    markets = await asyncio.to_thread(self.kalshi.open_markets, st.series)
                except (KalshiError, requests.RequestException) as e:
                    log.error("%s market refresh: %s", st.series, e)
                    continue
                st.last_refresh = time.time()
                quotes = [Quote.from_market(m) for m in markets
                          if m.get("status") in ("active", "open")]
                quotes = [q for q in quotes if q.open_ts <= time.time() < q.close_ts]
                if not quotes:
                    continue
                q = min(quotes, key=lambda x: x.close_ts)
                new = q.ticker != st.ticker
                st.ticker, st.open_ts, st.close_ts, st.strike = q.ticker, q.open_ts, q.close_ts, q.strike
                st.rest_quote, st.rest_quote_ts = q, time.time()
                self.ticker_series[q.ticker] = st.series
                if new:
                    log.warning("%s: new window %s strike=%s closes %s", st.series, q.ticker,
                                q.strike, time.strftime("%H:%M:%S", time.localtime(q.close_ts)))
                    if self.ws is not None:
                        await self.ws.add_markets([q.ticker])
                elif self.use_kalshi_ws:
                    book = self.books.get(q.ticker)
                    if book and book.ready:
                        bid, _, ask, _ = book.top()
                        if abs(bid - q.yes_bid) > 0.011 or abs(ask - q.yes_ask) > 0.011:
                            log.info("%s WS book %.2f/%.2f vs REST %.2f/%.2f", q.ticker,
                                     bid, ask, q.yes_bid, q.yes_ask)
                st.wake.set()
            await asyncio.sleep(cfg.rest_quote_interval_s if not self.use_kalshi_ws else 1.0)

    async def refresh_vol(self) -> None:
        while True:
            for st in self.states.values():
                await asyncio.to_thread(st.vol.refresh)
            await asyncio.sleep(60)

    async def refresh_balance(self) -> None:
        """Live only. Also keeps the HTTPS connection to Kalshi warm for order placement."""
        while True:
            try:
                self._balance = await asyncio.to_thread(self.kalshi.balance_dollars)
            except (KalshiError, requests.RequestException) as e:
                log.error("balance: %s", e)
            await asyncio.sleep(15)

    async def heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.heartbeat_s)
            for st in self.states.values():
                st.wake.set()

    # ---------------------------------------------------------------- risk
    def size_order(self, q: Quote, sig: Signal, now: float) -> tuple[int, str]:
        cfg = self.cfg
        if os.path.exists(cfg.kill_switch_file):
            return 0, f"kill switch file '{cfg.kill_switch_file}' present"
        day_pnl = self.ledger.realized_pnl_since(utc_day_start(), self.ledger_mode)
        if day_pnl <= -cfg.daily_loss_limit:
            return 0, f"daily loss limit hit ({day_pnl:+.2f})"

        mkt_cost, entries, last_ts, direction = self.ledger.market_exposure(q.ticker)
        if direction is not None and bool(direction) != sig.buy_yes:
            return 0, "already positioned on the other side"
        if entries >= cfg.max_entries_per_market:
            return 0, "max entries for this market"
        if now - last_ts < cfg.entry_cooldown_s:
            return 0, "cooldown"

        unit = sig.price + sig.price * (1 - sig.price) * cfg.fee_rate
        bankroll = self.bankroll()
        budget = min(
            cfg.kelly_fraction * sig.kelly * bankroll,
            cfg.max_cost_per_market - mkt_cost,
            cfg.max_cost_per_window - self.ledger.window_cost(q.close_ts),
            bankroll,
        )
        n = int(min(math.floor(budget / unit), cfg.max_contracts_per_order, math.floor(sig.max_size)))
        if n < 1:
            return 0, f"size 0 (budget ${budget:.2f})"
        return n, "ok"

    # ------------------------------------------------------------ execution
    async def execute(self, st: SeriesState, q: Quote, sig: Signal, n: int, tau: float) -> None:
        cfg = self.cfg
        t0 = time.time()
        spot_age_ms = (t0 - st.spot.ts) * 1000
        if cfg.mode == "paper":
            filled, price = n, sig.price
            fee = taker_fee(price, filled, cfg.fee_rate)
            order_id = "paper"
            rtt_ms = 0.0
        else:
            try:
                resp = await asyncio.to_thread(self.kalshi.create_order, q.ticker, sig.buy_yes,
                                               n, sig.yes_price)
            except (KalshiError, requests.RequestException) as e:
                log.error("%s order failed: %s", q.ticker, e)
                return
            rtt_ms = (time.time() - t0) * 1000
            filled = int(float(resp.get("fill_count", 0)))
            order_id = resp.get("order_id", "")
            if filled <= 0:
                log.warning("%s IOC not filled (order %s, rtt %.0f ms)", q.ticker, order_id, rtt_ms)
                return
            avg_yes = float(resp.get("average_fill_price", sig.yes_price))
            price = avg_yes if sig.buy_yes else 1.0 - avg_yes
            fee = float(resp.get("average_fee_paid", 0)) * filled
        self.ledger.record_trade(
            ts=time.time(), mode=self.ledger_mode, series=st.series, ticker=q.ticker, close_ts=q.close_ts,
            buy_yes=int(sig.buy_yes), count=filled, price=price, fee=fee,
            p_model=sig.p_win if sig.buy_yes else 1 - sig.p_win,
            edge=sig.edge, tau=tau, order_id=order_id)
        log.warning("[%s] BUY %d %s %s @ %.2f (fee %.2f)  p_win=%.3f edge=%+.3f  tau=%.0fs  "
                    "spot age %.0f ms%s", cfg.mode.upper(), filled, "YES" if sig.buy_yes else "NO",
                    q.ticker, price, fee, sig.p_win, sig.edge, tau, spot_age_ms,
                    f", order rtt {rtt_ms:.0f} ms" if cfg.mode == "live" else "")

    # -------------------------------------------------------------- settle
    async def settle_loop(self) -> None:
        while True:
            await asyncio.sleep(20)
            for ticker in self.ledger.unsettled_tickers(time.time()):
                try:
                    m = await asyncio.to_thread(self.kalshi.market, ticker)
                except (KalshiError, requests.RequestException) as e:
                    log.debug("settle lookup %s failed: %s", ticker, e)
                    continue
                result = (m.get("result") or "").lower()
                if result in ("yes", "no"):
                    for t in self.ledger.settle(ticker, result):
                        won = (result == "yes") == bool(t["buy_yes"])
                        log.warning("SETTLED %s -> %s : %s %d contracts",
                                    ticker, result.upper(), "WON" if won else "LOST", t["count"])
                    self.books.pop(ticker, None)

    # ------------------------------------------------------------ evaluate
    def realized_minute(self, st: SeriesState, now: float) -> tuple[float | None, float | None]:
        """(average, seconds observed) of the settlement minute so far, if trustworthy."""
        sp = st.spot
        if self.use_kalshi_ws:
            if (sp.final_avg is not None and abs(sp.final_end_ts - now) < 3.0
                    and st.close_ts - AVG_WINDOW_S <= sp.final_end_ts <= st.close_ts + 1):
                return sp.final_avg, float(sp.final_n)
            return None, None
        avg_start = st.close_ts - AVG_WINDOW_S
        avg, first = sp.average_since(avg_start)
        if avg is not None and first - avg_start <= 3.0:
            return avg, None
        return None, None

    def status(self, st: SeriesState, msg: str, reason: str, kind: str = "wait",
               data: dict | None = None) -> None:
        """Record the latest decision for the GUI (plain English) and the log (terse)."""
        st.view = {**(data or {}), "reason": reason, "kind": kind, "ts": time.time()}
        now = time.time()
        if now - st.last_status_log >= self.cfg.status_log_interval_s:
            st.last_status_log = now
            log.info(msg)

    async def evaluator(self, st: SeriesState) -> None:
        cfg = self.cfg
        while True:
            await st.wake.wait()
            st.wake.clear()
            wait = cfg.min_eval_interval_s - (time.time() - st.last_eval)
            if wait > 0:
                await asyncio.sleep(wait)
                st.wake.clear()
            st.last_eval = now = time.time()
            try:
                await self.evaluate_once(st, now)
            except Exception as e:  # keep the series alive whatever happens
                log.exception("%s evaluate: %s", st.series, e)

    async def evaluate_once(self, st: SeriesState, now: float) -> None:
        cfg = self.cfg
        q, why = self.current_quote(st)
        if q is None:
            friendly = {"no active window": "Waiting for the next 15-minute round to open.",
                        "waiting for order book snapshot": "Connecting to Kalshi...",
                        "local book crossed (resyncing)": "Re-syncing prices with Kalshi...",
                        "stale REST quote": "Waiting for fresh prices from Kalshi..."}.get(why, why)
            return self.status(st, f"{st.series}: {why}", friendly)
        base = {"ticker": q.ticker, "open_ts": q.open_ts, "close_ts": q.close_ts,
                "strike": q.strike, "bid": q.yes_bid, "ask": q.yes_ask}
        if not q.strike:
            return self.status(st, f"{q.ticker}: strike not set yet",
                               "New round starting - waiting for its start price.", data=base)
        spot = st.spot.value
        if spot is None:
            return self.status(st, f"{q.ticker}: waiting for spot",
                               "Waiting for the live coin price...", data=base)
        tau = q.close_ts - now
        if tau <= 0:
            return
        sigma = st.vol.get() * cfg.vol_multiplier
        realized, realized_n = (None, None)
        if tau <= AVG_WINDOW_S:
            realized, realized_n = self.realized_minute(st, now)
        basis = cfg.basis_bps_index if self.use_kalshi_ws else cfg.basis_bps
        p = prob_yes(spot, q.strike, tau, sigma, realized, basis, realized_n)
        data = {**base, "spot": spot, "p": p}

        if now - st.last_snapshot.get(q.ticker, 0) >= cfg.snapshot_every_s:
            st.last_snapshot[q.ticker] = now
            self.ledger.record_snapshot(
                ts=now, series=st.series, ticker=q.ticker, close_ts=q.close_ts, tau=tau,
                spot=spot, strike=q.strike, sigma=sigma, p_model=p,
                yes_bid=q.yes_bid, yes_ask=q.yes_ask)

        fmt = (lambda x: f"{x:,.2f}") if spot >= 100 else (lambda x: f"{x:.4f}")
        head = (f"{q.ticker} tau={tau:4.0f}s spot={fmt(spot)} strike={fmt(q.strike)} "
                f"p={p:.3f} mkt={q.yes_bid:.2f}/{q.yes_ask:.2f}")
        if now - st.spot.ts > cfg.max_spot_age_s:
            return self.status(st, head + " | stale spot",
                               "Live price feed is delayed - not betting until it catches up.", data=data)
        if tau > (q.close_ts - q.open_ts) - cfg.skip_first_s:
            return self.status(st, head + " | opening minute",
                               f"Round just opened - waiting {cfg.skip_first_s:.0f}s before betting.",
                               data=data)
        if tau < cfg.skip_last_s:
            return self.status(st, head + " | too close to expiry",
                               "Round is about to end - no new bets.", data=data)
        if tau <= AVG_WINDOW_S and realized is None:
            return self.status(st, head + " | missing settlement-minute data",
                               "Final minute: not enough price data to bet safely.", data=data)

        sig, why = evaluate(q, p, cfg)
        if sig is None:
            if why.startswith("edge"):
                best = float(why.split()[1])
                friendly = (f"No bet: the market price looks fair. Bot's advantage "
                            f"{best * 100:+.1f}c, needs at least {cfg.min_edge * 100:.0f}c after fees.")
            elif why.startswith("spread"):
                friendly = "No bet: buy and sell prices are too far apart right now."
            elif why.startswith("price"):
                friendly = "No bet: the outcome is already nearly certain (price too extreme)."
            else:
                friendly = "No bet: Kalshi has no offers on one side right now."
            return self.status(st, head + f" | {why}", friendly, "nobet", data)
        n, why = self.size_order(q, sig, now)
        side = "UP" if sig.buy_yes else "DOWN"
        if n == 0:
            if why.startswith("kill"):
                friendly = "Paused: a STOP file is in the bot's folder."
            elif why.startswith("daily"):
                friendly = "Paused for today: the daily loss limit was reached."
            elif why.startswith("already"):
                friendly = "Already holding the opposite bet this round."
            elif why.startswith("max entries"):
                friendly = f"Already bet {cfg.max_entries_per_market} times this round (the limit)."
            elif why == "cooldown":
                friendly = f"Found a {side} opportunity - waiting between bets ({cfg.entry_cooldown_s:.0f}s)."
            else:
                friendly = f"Found a {side} opportunity, but this round's spending limit is used up."
            return self.status(st, head + f" | signal {'YES' if sig.buy_yes else 'NO'} "
                                          f"edge {sig.edge:+.3f} blocked: {why}", friendly, "blocked", data)
        await self.execute(st, q, sig, n, tau)
        self.status(st, head + " | traded",
                    f"Bet placed: {side} at {sig.price * 100:.0f}c (advantage {sig.edge * 100:.1f}c).",
                    "bet", data)

    # ----------------------------------------------------------------- run
    def request_stop(self) -> None:
        """Thread-safe: ask a running bot to shut down."""
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)

    async def run_async(self, duration_s: float | None = None) -> None:
        cfg = self.cfg
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        feed = "Kalshi WebSocket (order book + CF Benchmarks index)" if self.use_kalshi_ws \
            else "Coinbase WebSocket spot + Kalshi REST quotes (no API key)"
        log.warning("Starting %s mode on Kalshi %s; series: %s; feed: %s; db: %s",
                    cfg.mode.upper(), cfg.env, ", ".join(cfg.series), feed, cfg.db_path)
        tasks = [self.refresh_markets(), self.refresh_vol(), self.settle_loop(), self.heartbeat()]
        tasks += [self.evaluator(st) for st in self.states.values()]
        if self.use_kalshi_ws:
            self.ws = KalshiWS(self.kalshi, {s: CF_INDEX[s] for s in self.states},
                               {s: st.spot for s, st in self.states.items()},
                               self.books, self.ticker_series, self.on_update, url=cfg.ws_url)
            tasks.append(self.ws.run())
        else:
            tasks.append(CoinbaseWS({s: st.product for s, st in self.states.items()},
                                    {s: st.spot for s, st in self.states.items()},
                                    self.on_update).run())
        if cfg.mode == "live":
            self._balance = await asyncio.to_thread(self.kalshi.balance_dollars)
            log.warning("LIVE: real orders will be sent. Balance $%.2f. Create a file named "
                        "'%s' to stop new entries.", self._balance, cfg.kill_switch_file)
            tasks.append(self.refresh_balance())
        running = [asyncio.ensure_future(t) for t in tasks]
        waiters = [asyncio.ensure_future(self._stop.wait()), asyncio.gather(*running)]
        if duration_s:
            waiters.append(asyncio.ensure_future(asyncio.sleep(duration_s)))
        try:
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            for d in done:
                if not d.cancelled() and d.exception():
                    raise d.exception()
        finally:
            for t in running + waiters:
                t.cancel()
            await asyncio.gather(*running, *waiters, return_exceptions=True)
            self.ledger.db.close()
            log.warning("Bot stopped.")

    def run(self, duration_s: float | None = None) -> None:
        try:
            asyncio.run(self.run_async(duration_s))
        except KeyboardInterrupt:
            log.warning("Stopped.")
