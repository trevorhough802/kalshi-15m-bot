"""Event-driven bot: feed update -> model -> signal -> risk -> execute. Settles in the background."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time

import requests

from . import clock
from .book import OrderBook
from .client import KalshiClient, KalshiError
from .config import CF_INDEX, Config
from .feeds import CoinbaseWS, KalshiWS, SpotState
from .guards import jump_z, quiet_reason, realized_sigma
from .learner import LEDGER_GROUP, Learner, prior_for
from .ledger import Ledger, utc_day_start
from .model import AVG_WINDOW_S, horizon_vol_scale, market_blend, prob_yes, reversion_spot, taker_fee
from .spot import VolEstimator
from .strategy import Exit, Quote, Signal, evaluate, evaluate_exit

log = logging.getLogger("bot")


def friendly_kalshi_error(e: Exception) -> str:
    """Plain-English explanation of a Kalshi API error, for the app window."""
    text = str(e)
    if "timestamp" in text:
        return ("Kalshi rejected the request because this PC's clock is off. Turn on 'Set time "
                "automatically' in Windows Settings > Time & language, then press Start again.")
    if "401" in text:
        return ("Kalshi didn't accept your API key. Check the key ID, the key file, and whether it's "
                "a Real or Demo key (Settings > Kalshi Account > Test Connection).")
    if "403" in text:
        return ("Your API key can't trade: it's read-only. Create a key with trading permission "
                "on kalshi.com to use Real Money or Demo.")
    return f"Kalshi returned an error: {text[:200]}"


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
        self.feed_final: dict[str, float] = {}   # ticker -> our feed's settlement-minute average
        self.basis = (0.0, 0.0, 0)               # learned feed-vs-index gap: mean bps, sd bps, n
        self.jump_until = 0.0
        self.last_exit: dict[str, float] = {}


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
        for st in self.states.values():
            st.vol.long_weight, st.vol.long_min = cfg.vol_long_weight, cfg.vol_long_min
            st.vol.range_weight = cfg.vol_range_weight
        self.books: dict[str, OrderBook] = {}
        self.ticker_series: dict[str, str] = {}
        self.ws: KalshiWS | None = None
        self._balance: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        # trades on Kalshi's demo exchange are kept apart from real-money ones
        self._settle_next: dict[str, tuple[float, int]] = {}
        self.ledger_mode = "demo" if cfg.mode == "live" and cfg.env == "demo" else cfg.mode
        self.order_rtt_ms: float | None = None
        for st in self.states.values():
            st.basis = self.ledger.basis_stats(st.series, self.cfg.basis_window, self.cfg.basis_halflife)
        self.learner = Learner(cfg.db_path, LEDGER_GROUP.get(self.ledger_mode, "pooled"), prior_for(cfg))
        self._learn_wake: asyncio.Event | None = None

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
        if q is None or q.ticker != st.ticker or clock.now() - st.rest_quote_ts > self.cfg.max_quote_age_s:
            return None, "stale REST quote"
        return q, "ok"

    async def refresh_markets(self) -> None:
        """Find each series' active window via REST. In no-key mode this is also the quote feed."""
        cfg = self.cfg
        while True:
            now = clock.now()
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
                st.last_refresh = clock.now()
                quotes = [Quote.from_market(m) for m in markets
                          if m.get("status") in ("active", "open")]
                quotes = [q for q in quotes if q.open_ts <= clock.now() < q.close_ts]
                if not quotes:
                    continue
                q = min(quotes, key=lambda x: x.close_ts)
                new = q.ticker != st.ticker
                st.ticker, st.open_ts, st.close_ts, st.strike = q.ticker, q.open_ts, q.close_ts, q.strike
                st.rest_quote, st.rest_quote_ts = q, clock.now()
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

    async def keep_warm(self) -> None:
        """Live only: keep the dedicated order connection open (no TLS handshake on the first order)."""
        while True:
            try:
                await asyncio.to_thread(self.kalshi.warm)
            except requests.RequestException as e:
                log.debug("keep-warm: %s", e)
            await asyncio.sleep(self.cfg.keep_warm_s)

    async def clock_sync_loop(self) -> None:
        """Re-measure the PC-vs-Kalshi clock offset every 10 minutes (PC clocks drift)."""
        while True:
            await asyncio.sleep(600)
            try:
                await asyncio.to_thread(self.kalshi.sync_clock)
            except requests.RequestException as e:
                log.debug("clock sync: %s", e)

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
    async def paper_fill(self, st: SeriesState, yes_bid_side: bool, limit_yes: float,
                         n: int) -> tuple[int, float]:
        """Simulate an IOC order: wait one order round trip, then fill against the book as it is
        then, only at or better than the limit, and only part of the displayed size.
        Returns (contracts filled, average YES price)."""
        cfg = self.cfg
        await asyncio.sleep((self.order_rtt_ms or cfg.paper_latency_ms) / 1000.0)
        q, _ = self.current_quote(st)
        if q is None:
            return 0, limit_yes
        if yes_bid_side:                         # buying YES: takes the YES ask
            px, size = q.yes_ask, q.yes_ask_size
            ok = 0 < px <= limit_yes + 1e-9
        else:                                    # selling YES / buying NO: takes the YES bid
            px, size = q.yes_bid, q.yes_bid_size
            ok = 0 < px and px >= limit_yes - 1e-9
        if not ok:
            return 0, limit_yes
        return int(min(n, math.floor(size * cfg.paper_fill_ratio))), px

    async def send_order(self, st: SeriesState, ticker: str, yes_bid_side: bool, n: int,
                         limit_yes: float, reduce_only: bool = False) -> tuple[int, float, float | None, str, float]:
        """(filled, average YES price, fee or None for 'compute it', order id, round trip ms)."""
        t0 = clock.now()
        if self.cfg.mode == "paper":
            filled, px = await self.paper_fill(st, yes_bid_side, limit_yes, n)
            return filled, px, None, "paper", (clock.now() - t0) * 1000
        resp = await asyncio.to_thread(self.kalshi.create_order, ticker, yes_bid_side, n,
                                       limit_yes, reduce_only=reduce_only)
        rtt = (clock.now() - t0) * 1000
        self.order_rtt_ms = rtt if self.order_rtt_ms is None else 0.8 * self.order_rtt_ms + 0.2 * rtt
        filled = int(float(resp.get("fill_count", 0)))
        px = float(resp.get("average_fill_price") or limit_yes)
        fee = float(resp.get("average_fee_paid") or 0) * filled
        return filled, px, fee, resp.get("order_id", ""), rtt

    async def execute(self, st: SeriesState, q: Quote, sig: Signal, n: int, tau: float) -> int:
        cfg = self.cfg
        spot_age_ms = (clock.now() - st.spot.ts) * 1000
        try:
            filled, avg_yes, fee, order_id, rtt_ms = await self.send_order(
                st, q.ticker, sig.buy_yes, n, sig.yes_price)
        except (KalshiError, requests.RequestException) as e:
            log.error("%s order failed: %s", q.ticker, e)
            return 0
        if filled <= 0:
            log.warning("%s IOC not filled - price moved (order %s, rtt %.0f ms)", q.ticker, order_id, rtt_ms)
            return 0
        price = avg_yes if sig.buy_yes else 1.0 - avg_yes
        if fee is None:
            fee = taker_fee(price, filled, cfg.fee_rate)
        self.ledger.record_trade(
            ts=clock.now(), mode=self.ledger_mode, series=st.series, ticker=q.ticker, close_ts=q.close_ts,
            buy_yes=int(sig.buy_yes), count=filled, price=price, fee=fee,
            p_model=sig.p_win if sig.buy_yes else 1 - sig.p_win,
            edge=sig.edge, tau=tau, order_id=order_id)
        log.warning("[%s] BUY %d %s %s @ %.2f (fee %.2f)  p_win=%.3f edge=%+.3f  tau=%.0fs  "
                    "spot age %.0f ms, order rtt %.0f ms", cfg.mode.upper(), filled,
                    "YES" if sig.buy_yes else "NO", q.ticker, price, fee, sig.p_win, sig.edge, tau,
                    spot_age_ms, rtt_ms)
        return filled

    async def execute_exit(self, st: SeriesState, q: Quote, ex: Exit, n: int, tau: float) -> int:
        cfg = self.cfg
        try:
            # sell YES = ask at the YES bid; sell NO = bid at the YES ask
            filled, avg_yes, fee, order_id, rtt_ms = await self.send_order(
                st, q.ticker, not ex.held_yes, n, ex.yes_price, reduce_only=True)
        except (KalshiError, requests.RequestException) as e:
            log.error("%s exit order failed: %s", q.ticker, e)
            return 0
        if filled <= 0:
            log.warning("%s exit IOC not filled - price moved (rtt %.0f ms)", q.ticker, rtt_ms)
            return 0
        price = avg_yes if ex.held_yes else 1.0 - avg_yes
        if fee is None:
            fee = taker_fee(price, filled, cfg.fee_rate)
        done = self.ledger.record_exit(
            ts=clock.now(), mode=self.ledger_mode, series=st.series, ticker=q.ticker,
            buy_yes=int(ex.held_yes), count=filled, price=price, fee=fee, p_hold=ex.hold,
            p_hold_hi=ex.hold_hi, tau=tau, order_id=order_id)
        log.warning("[%s] SELL %d %s %s @ %.2f (fee %.2f)  worth holding %.3f (at most %.3f)  "
                    "gain %+.3f/contract  tau=%.0fs, order rtt %.0f ms", cfg.mode.upper(), filled,
                    "YES" if ex.held_yes else "NO", q.ticker, price, fee, ex.hold, ex.hold_hi,
                    ex.net - ex.hold, tau, rtt_ms)
        for t in done:
            log.warning("SOLD EARLY %s : %s $%.2f on %d contracts", q.ticker,
                        "PROFIT" if t["pnl"] > 0 else "LOSS", abs(t["pnl"]), t["count"])
        return filled

    # -------------------------------------------------------------- settle
    async def settle_loop(self) -> None:
        while True:
            await asyncio.sleep(5)       # results usually post within a minute of the close
            now = clock.now()
            for ticker in self.ledger.unsettled_tickers(now, grace_s=5):
                due, tries = self._settle_next.get(ticker, (0.0, 0))
                if now < due:
                    continue
                # back off: 5s, 10s, 15s ... up to 2 min, so stuck rounds are not polled endlessly
                self._settle_next[ticker] = (now + min(120.0, 5.0 * (tries + 1)), tries + 1)
                try:
                    m = await asyncio.to_thread(self.kalshi.market, ticker)
                except (KalshiError, requests.RequestException) as e:
                    log.debug("settle lookup %s failed: %s", ticker, e)
                    continue
                result = (m.get("result") or "").lower()
                if result in ("yes", "no"):
                    self._settle_next.pop(ticker, None)
                    for t in self.ledger.settle(ticker, result):
                        won = (result == "yes") == bool(t["buy_yes"])
                        log.warning("SETTLED %s -> %s : %s %d contracts",
                                    ticker, result.upper(), "WON" if won else "LOST",
                                    t["count"] - t["closed"])
                    self.books.pop(ticker, None)
                    self.learn_basis(ticker, m)
                    if self._learn_wake is not None:
                        self._learn_wake.set()

    async def learn_loop(self) -> None:
        """Self-learning: refit within seconds of each settled round (and catch up on history)."""
        was = self.learner.active
        while True:
            try:
                await asyncio.wait_for(self._learn_wake.wait(), timeout=15)
            except asyncio.TimeoutError:
                pass
            self._learn_wake.clear()
            try:
                added = await asyncio.to_thread(self.learner.update, 20.0)
            except Exception as e:     # never let learning stop trading
                log.error("Self-learning update failed: %s", e)
                continue
            st = self.learner.status
            if added:
                log.info("Self-learning: learned from %d new round(s); %d rounds of evidence", added,
                         st.get("total_rounds", 0))
            if self.learner.active != was:
                was = self.learner.active
                if was:
                    log.warning("Self-learning switched ON: it beat %s on %d unseen rounds "
                                "(%.1f%% more accurate).", st.get("base_name", "the raw model"), st["rounds"],
                                100 * (st.get("gain") or 0))
                else:
                    log.warning("Self-learning switched OFF: it is no longer clearly more accurate "
                                "than %s, so the bot uses that.", st.get("base_name", "the raw model"))

    def learn_basis(self, ticker: str, m: dict) -> None:
        """No-key mode: compare our feed's final-minute average with the official settlement value."""
        try:
            settle_value = float(m.get("expiration_value") or 0)
        except (TypeError, ValueError):
            return
        for st in self.states.values():
            avg = st.feed_final.pop(ticker, None)
            if avg is None or settle_value <= 0:
                continue
            bps = self.ledger.record_basis(clock.now(), st.series, ticker, avg, settle_value)
            st.basis = self.ledger.basis_stats(st.series, self.cfg.basis_window, self.cfg.basis_halflife)
            mean, sd, n = st.basis
            log.info("%s feed gap %+.2f bps (learned: %+.2f +/- %.2f bps over %d rounds)",
                     ticker, bps, mean, sd, n)

    def feed_adjustment(self, st: SeriesState) -> tuple[float, float]:
        """(bias bps to remove from our spot, price-noise bps for the model)."""
        cfg = self.cfg
        if self.use_kalshi_ws:
            return 0.0, cfg.basis_bps_index
        mean, sd, n = st.basis
        if not cfg.learn_basis or n == 0:
            return 0.0, cfg.basis_bps
        w = n / (n + cfg.basis_prior_n)            # trust the learned gap more as rounds add up
        noise = math.sqrt(w * sd * sd + (1 - w) * cfg.basis_bps ** 2)
        return w * mean, max(noise, cfg.basis_bps_index)

    def sigma_for(self, st: SeriesState, now: float) -> tuple[float, float]:
        """(per-second volatility for the model, size of the latest 10s move in std devs)."""
        cfg = self.cfg
        candle = st.vol.get()
        live, _ = realized_sigma(st.spot.secs, now, cfg.live_vol_window_s)
        z = jump_z(st.spot.secs, now, candle) if candle > 0 else 0.0
        if z >= cfg.jump_z and now >= st.jump_until:
            log.warning("%s: sudden price move (%.1f std devs in 10s) - pausing new bets for %.0fs",
                        st.series, z, cfg.jump_pause_s)
            st.jump_until = now + cfg.jump_pause_s
        return max(candle, live or 0.0) * cfg.vol_multiplier, z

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
        st.view = {**(data or {}), "reason": reason, "kind": kind, "ts": clock.now()}
        now = clock.now()
        if now - st.last_status_log >= self.cfg.status_log_interval_s:
            st.last_status_log = now
            log.info(msg)

    async def evaluator(self, st: SeriesState) -> None:
        cfg = self.cfg
        while True:
            await st.wake.wait()
            st.wake.clear()
            wait = cfg.min_eval_interval_s - (clock.now() - st.last_eval)
            if wait > 0:
                await asyncio.sleep(wait)
                st.wake.clear()
            st.last_eval = now = clock.now()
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
        if not self.use_kalshi_ws and 0 < tau <= 2.0:
            avg, first = st.spot.average_since(q.close_ts - AVG_WINDOW_S)
            if avg is not None and first - (q.close_ts - AVG_WINDOW_S) <= 3.0:
                st.feed_final[q.ticker] = avg
        if tau <= 0:
            return
        sigma, _ = self.sigma_for(st, now)
        sigma *= horizon_vol_scale(tau, cfg.vol_multiplier_short)
        realized, realized_n = (None, None)
        if tau <= AVG_WINDOW_S:
            realized, realized_n = self.realized_minute(st, now)
        bias_bps, basis = self.feed_adjustment(st)
        spot_m = spot / (1 + bias_bps * 1e-4)
        realized_m = realized / (1 + bias_bps * 1e-4) if realized is not None else None
        if cfg.blend_reversion and 0 < q.yes_bid <= q.yes_ask < 1:   # only where the market blend applies
            lookback = 60.0 * cfg.blend_reversion_min
            past = st.spot.price_at(now - lookback)     # spot.secs keeps 20 minutes
            if past is not None:
                spot_m = reversion_spot(spot_m, past / (1 + bias_bps * 1e-4), lookback, cfg.blend_reversion, tau)
        p_raw = prob_yes(spot_m, q.strike, tau, sigma, realized_m, basis, realized_n, cfg.tail_df)
        def blend(x: float, b: float, a: float) -> float:
            return market_blend(x, b, a, cfg.market_blend_model, cfg.market_blend_mid)
        learn = (lambda x, b, a: self.learner.adjust(x, b, a, blend)) if cfg.self_learn else blend
        p = learn(p_raw, q.yes_bid, q.yes_ask)
        data = {**base, "spot": spot, "p": p}

        fmt = (lambda x: f"{x:,.2f}") if spot >= 100 else (lambda x: f"{x:.4f}")
        head = (f"{q.ticker} tau={tau:4.0f}s spot={fmt(spot)} strike={fmt(q.strike)} "
                f"p={p:.3f} mkt={q.yes_bid:.2f}/{q.yes_ask:.2f}")
        if now - st.spot.ts > cfg.max_spot_age_s:
            return self.status(st, head + " | stale spot",
                               "Live price feed is delayed - not betting until it catches up.", data=data)

        # accuracy sample: only with a fresh price feed and a two-sided market, so the bot and
        # the market are compared on the same information at the same moment
        if (now - st.last_snapshot.get(q.ticker, 0) >= cfg.snapshot_every_s
                and 0 < q.yes_bid <= q.yes_ask < 1):
            st.last_snapshot[q.ticker] = now
            self.ledger.record_snapshot(
                ts=now, mode=self.ledger_mode, series=st.series, ticker=q.ticker, close_ts=q.close_ts, tau=tau,
                spot=spot, strike=q.strike, sigma=sigma, p_model=p, p_raw=p_raw,
                yes_bid=q.yes_bid, yes_ask=q.yes_ask)

        # ---- early exit: sell a held position when the bid beats the model's value of holding
        held_n, held_dir, _ = self.ledger.holding(q.ticker, self.ledger_mode)
        if held_n and cfg.early_exit and tau > cfg.exit_min_tau_s and not (tau <= AVG_WINDOW_S and realized is None):
            scen = [learn(prob_yes(spot_m, q.strike, tau, sigma * k, realized_m, basis * b, realized_n,
                                   cfg.tail_df),
                          q.yes_bid, q.yes_ask)
                    for k in (cfg.exit_vol_lo, 1.0, cfg.exit_vol_hi) for b in (1.0, cfg.exit_basis_mult)]
            ex, verdict = evaluate_exit(q, bool(held_dir), p, scen, cfg)
            if ex is not None:
                data["hold"] = {"sell": ex.net, "keep": ex.hold, "keep_hi": ex.hold_hi}
                if verdict == "sell" and now - st.last_exit.get(q.ticker, 0) >= cfg.exit_cooldown_s:
                    st.last_exit[q.ticker] = now
                    n = int(min(held_n, math.floor(ex.max_size)))
                    if n >= 1:
                        sold = await self.execute_exit(st, q, ex, n, tau)
                        if sold:
                            return self.status(
                                st, head + f" | sold {sold}",
                                f"Sold {sold} early at {ex.price * 100:.0f}c: the market paid more than "
                                f"the bet is worth to the bot (at most {ex.hold_hi * 100:.0f}c).", "bet", data)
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
        if now < st.jump_until:
            return self.status(st, head + " | jump pause",
                               f"Big sudden price move - pausing new bets for "
                               f"{st.jump_until - now:.0f}s.", "blocked", data)
        news = quiet_reason(now, cfg.quiet_times_et, cfg.quiet_before_s, cfg.quiet_after_s)
        if news:
            return self.status(st, head + f" | news pause {news}",
                               f"Pausing new bets around the {news} ET US news release.", "blocked", data)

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
        if not await self.execute(st, q, sig, n, tau):
            return self.status(st, head + " | not filled",
                               f"Tried a {side} bet, but the price moved before the order landed.",
                               "nobet", data)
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
        self._learn_wake = asyncio.Event()
        self._learn_wake.set()           # catch up on rounds finished while the bot was off
        feed = "Kalshi WebSocket (order book + CF Benchmarks index)" if self.use_kalshi_ws \
            else "Coinbase WebSocket spot + Kalshi REST quotes (no API key)"
        log.warning("Starting %s mode on Kalshi %s; series: %s; feed: %s; db: %s",
                    cfg.mode.upper(), cfg.env, ", ".join(cfg.series), feed, cfg.db_path)
        try:
            await asyncio.to_thread(self.kalshi.sync_clock)
        except requests.RequestException as e:
            log.error("Couldn't check Kalshi's clock (%s); using this PC's clock.", e)
        tasks = [self.refresh_markets(), self.refresh_vol(), self.settle_loop(), self.learn_loop(), self.heartbeat(),
                 self.clock_sync_loop()]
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
            tasks.append(self.keep_warm())
            try:
                self._balance = await asyncio.to_thread(self.kalshi.balance_dollars)
            except KalshiError as e:
                raise SystemExit(friendly_kalshi_error(e)) from None
            except requests.RequestException:
                raise SystemExit("Couldn't reach Kalshi. Check your internet connection and press Start again.") from None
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
