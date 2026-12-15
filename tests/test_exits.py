import asyncio
import math
import os
import random
import tempfile
import time
import unittest
from datetime import datetime, timezone

from kalshi_bot.bot import Bot
from kalshi_bot.config import Config
from kalshi_bot.guards import et_offset_hours, jump_z, quiet_reason, realized_sigma
from kalshi_bot.ledger import Ledger
from kalshi_bot.model import fee_per_contract
from kalshi_bot.strategy import Quote, evaluate_exit


def quote(bid, ask, bid_sz=100, ask_sz=100):
    return Quote("KXBTC15M-T", 0, 900, 100.0, bid, ask, bid_sz, ask_sz)


class ExitRule(unittest.TestCase):
    cfg = Config()

    def test_holds_when_bid_is_below_hold_value(self):
        ex, verdict = evaluate_exit(quote(0.60, 0.62), True, 0.66, [0.62, 0.66, 0.70], self.cfg)
        self.assertEqual(verdict, "hold")
        self.assertAlmostEqual(ex.hold_hi, 0.70)

    def test_sells_when_bid_beats_every_scenario(self):
        ex, verdict = evaluate_exit(quote(0.80, 0.82), True, 0.66, [0.62, 0.66, 0.70], self.cfg)
        self.assertEqual(verdict, "sell")
        self.assertAlmostEqual(ex.net, 0.80 - fee_per_contract(0.80))
        self.assertTrue(ex.yes_price == 0.80 and ex.price == 0.80)

    def test_optimistic_scenario_blocks_a_marginal_sale(self):
        # beats the central value (0.66) but not the optimistic one (0.78): keep holding
        _, verdict = evaluate_exit(quote(0.72, 0.74), True, 0.66, [0.60, 0.66, 0.78], self.cfg)
        self.assertEqual(verdict, "hold")

    def test_no_side_sells_into_the_yes_ask(self):
        # holding NO, model P(yes)=0.6 -> NO worth 0.4; NO bid = 1 - 0.45 = 0.55
        ex, verdict = evaluate_exit(quote(0.43, 0.45), False, 0.60, [0.58, 0.62], self.cfg)
        self.assertEqual(verdict, "sell")
        self.assertAlmostEqual(ex.price, 0.55)
        self.assertAlmostEqual(ex.yes_price, 0.45)
        self.assertAlmostEqual(ex.hold_hi, 0.42)

    def test_no_buyers(self):
        ex, verdict = evaluate_exit(quote(0.0, 0.5, 0, 10), True, 0.5, [0.5], self.cfg)
        self.assertIsNone(ex)


class LedgerExits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.led = Ledger(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.led.db.close()

    def buy(self, n=10, price=0.40, fee=0.17, buy_yes=1, ts=None):
        self.led.record_trade(ts=ts or time.time(), mode="paper", series="KXBTC15M", ticker="T1",
                              close_ts=time.time() - 100, buy_yes=buy_yes, count=n, price=price,
                              fee=fee, p_model=0.5, edge=0.05, tau=300, order_id="paper")

    def sell(self, n, price, fee):
        return self.led.record_exit(ts=time.time(), mode="paper", series="KXBTC15M", ticker="T1",
                                    buy_yes=1, count=n, price=price, fee=fee, p_hold=0.6,
                                    p_hold_hi=0.65, tau=200, order_id="paper")

    def test_partial_exit_then_settlement(self):
        self.buy()
        done = self.sell(4, 0.70, 0.08)
        self.assertEqual(done, [])
        self.assertEqual(self.led.holding("T1", "paper")[0], 6)
        self.led.settle("T1", "yes")
        pnl = self.led.db.execute("SELECT pnl FROM trades").fetchone()[0]
        self.assertAlmostEqual(pnl, (4 * 0.70 - 0.08) + 6 - 10 * 0.40 - 0.17)

    def test_full_exit_closes_the_bet(self):
        self.buy()
        done = self.sell(10, 0.70, 0.15)
        self.assertEqual(len(done), 1)
        row = self.led.db.execute("SELECT status, result, pnl FROM trades").fetchone()
        self.assertEqual((row[0], row[1]), ("settled", "sold"))
        self.assertAlmostEqual(row[2], 10 * 0.70 - 0.15 - 10 * 0.40 - 0.17)
        self.assertEqual(self.led.holding("T1", "paper")[0], 0)
        self.assertEqual(self.led.settle("T1", "no"), [])        # nothing left to settle
        self.assertAlmostEqual(self.led.open_cost("paper"), 0.0)
        self.assertEqual(self.led.market_exposure("T1")[3], None)  # free to bet either side again

    def test_exit_is_spread_oldest_first(self):
        self.buy(n=3, ts=1000)
        self.buy(n=5, ts=2000)
        done = self.sell(4, 0.60, 0.04)
        self.assertEqual(len(done), 1)
        closed = [r[0] for r in self.led.db.execute("SELECT closed FROM trades ORDER BY ts")]
        self.assertEqual(closed, [3, 1])

    def test_old_database_gets_new_columns(self):
        self.led.db.close()
        import sqlite3
        path = os.path.join(self.tmp, "old.db")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, ts REAL, mode TEXT, series TEXT, "
                   "ticker TEXT, close_ts REAL, buy_yes INTEGER, count INTEGER, price REAL, fee REAL, "
                   "p_model REAL, edge REAL, tau REAL, order_id TEXT, status TEXT DEFAULT 'open', "
                   "result TEXT, pnl REAL)")
        db.execute("INSERT INTO trades (ticker, mode, count, price, fee, buy_yes) VALUES ('X','paper',2,0.5,0.02,1)")
        db.commit(); db.close()
        self.led = Ledger(path)
        self.assertEqual(self.led.holding("X", "paper")[0], 2)

    def test_basis_stats(self):
        for i, (feed, settle) in enumerate([(100.03, 100.0), (100.05, 100.0), (100.01, 100.0)]):
            self.led.record_basis(i, "KXBTC15M", f"T{i}", feed, settle)
        mean, sd, n = self.led.basis_stats("KXBTC15M")
        self.assertEqual(n, 3)
        self.assertAlmostEqual(mean, 3.0, places=6)
        self.assertAlmostEqual(sd, 2.0, places=6)
        # half-life of 1 round: weights 1, 1/2, 1/4 for newest (1), then 5, then 3
        mean, sd, n = self.led.basis_stats("KXBTC15M", halflife=1.0)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(mean, (1.0 + 0.5 * 5.0 + 0.25 * 3.0) / 1.75, places=6)
        self.assertAlmostEqual(sd, 2.0, places=6)                 # the sd stays a plain one

    def test_gap_mean(self):
        from kalshi_bot.ledger import gap_mean
        self.assertEqual(gap_mean([]), 0.0)
        self.assertEqual(gap_mean([], 5.0), 0.0)
        self.assertAlmostEqual(gap_mean([1.0, 2.0, 6.0]), 3.0)
        self.assertAlmostEqual(gap_mean([1.0, 2.0, 6.0], 1e9), 3.0, places=6)   # huge half-life = plain mean
        self.assertAlmostEqual(gap_mean([1.0, 2.0, 6.0], 1e-6), 1.0, places=6)  # tiny half-life = newest only


class Guards(unittest.TestCase):
    def test_eastern_offset(self):
        self.assertEqual(et_offset_hours(datetime(2027, 1, 15, 12, tzinfo=timezone.utc).timestamp()), -5)
        self.assertEqual(et_offset_hours(datetime(2027, 7, 15, 12, tzinfo=timezone.utc).timestamp()), -4)
        # 2027-03-14 is the 2nd Sunday of March: 06:59 UTC is still EST, 07:00 UTC is EDT
        self.assertEqual(et_offset_hours(datetime(2027, 3, 14, 6, 59, tzinfo=timezone.utc).timestamp()), -5)
        self.assertEqual(et_offset_hours(datetime(2027, 3, 14, 7, 0, tzinfo=timezone.utc).timestamp()), -4)

    def test_news_pause(self):
        # Wed 2027-07-14 08:33 EDT = 12:33 UTC
        ts = datetime(2027, 7, 14, 12, 33, tzinfo=timezone.utc).timestamp()
        self.assertEqual(quiet_reason(ts, "08:30", 120, 600), "08:30")
        self.assertIsNone(quiet_reason(ts + 3600, "08:30", 120, 600))
        self.assertIsNone(quiet_reason(ts, "", 120, 600))
        sat = datetime(2027, 7, 17, 12, 33, tzinfo=timezone.utc).timestamp()
        self.assertIsNone(quiet_reason(sat, "08:30", 120, 600))

    def test_realized_sigma_recovers_true_vol(self):
        rng = random.Random(1)
        sigma, p, now = 2e-4, 100.0, 10_000
        secs = []
        for s in range(now - 600, now + 1):
            p *= math.exp(rng.gauss(0, sigma))
            secs.append((s, p))
        est, n = realized_sigma(secs, now, 600)
        self.assertGreater(n, 100)
        self.assertAlmostEqual(est / sigma, 1.0, delta=0.2)

    def test_jump_detection(self):
        secs = [(s, 100.0) for s in range(0, 30)] + [(30, 101.0)]
        self.assertGreater(jump_z(secs, 30, 2e-4), 6)
        self.assertLess(jump_z(secs[:-1], 29, 2e-4), 1)


class PaperFills(unittest.TestCase):
    def make_bot(self):
        tmp = tempfile.mkdtemp()
        cfg = Config(mode="paper", db_path=os.path.join(tmp, "b.db"), paper_latency_ms=1,
                     paper_fill_ratio=0.5, series={"KXBTC15M": "BTC-USD"})
        bot = Bot(cfg)
        st = bot.states["KXBTC15M"]
        st.ticker = "T"
        st.rest_quote = Quote("T", 0, time.time() + 300, 100.0, 0.48, 0.50, 40, 30)
        st.rest_quote_ts = time.time()
        return bot, st

    def test_fills_part_of_displayed_size_at_the_current_price(self):
        bot, st = self.make_bot()
        filled, px = asyncio.run(bot.paper_fill(st, True, 0.50, 100))
        self.assertEqual((filled, px), (15, 0.50))       # 50% of 30 at the ask
        filled, px = asyncio.run(bot.paper_fill(st, False, 0.48, 100))
        self.assertEqual((filled, px), (20, 0.48))       # 50% of 40 at the bid
        bot.ledger.db.close()

    def test_no_fill_if_price_moved_past_the_limit(self):
        bot, st = self.make_bot()
        filled, _ = asyncio.run(bot.paper_fill(st, True, 0.49, 10))   # ask is 0.50 now
        self.assertEqual(filled, 0)
        bot.ledger.db.close()

    def test_learned_gap_shrinks_toward_prior(self):
        bot, st = self.make_bot()
        st.basis = (4.0, 1.0, 10)          # 10 rounds -> half weight with basis_prior_n=10
        bias, noise = bot.feed_adjustment(st)
        self.assertAlmostEqual(bias, 2.0)
        self.assertAlmostEqual(noise, math.sqrt(0.5 * 1.0 + 0.5 * bot.cfg.basis_bps ** 2))
        bot.ledger.db.close()


if __name__ == "__main__":
    unittest.main()


class EngineExit(unittest.TestCase):
    def test_engine_sells_when_market_overpays_and_holds_otherwise(self):
        tmp = tempfile.mkdtemp()
        cfg = Config(mode="paper", db_path=os.path.join(tmp, "e.db"), paper_latency_ms=1,
                     paper_fill_ratio=1.0, series={"KXBTC15M": "BTC-USD"}, quiet_times_et="")
        bot = Bot(cfg)
        st = bot.states["KXBTC15M"]
        now = time.time()
        st.vol.sigma = 1e-4
        st.spot.set(100.0)                      # spot == strike, 5 min left -> model ~ 50%
        st.ticker = "T"
        bot.ledger.record_trade(ts=now - 60, mode="paper", series="KXBTC15M", ticker="T",
                                close_ts=now + 300, buy_yes=1, count=10, price=0.45, fee=0.17,
                                p_model=0.55, edge=0.05, tau=360, order_id="paper")

        def set_quote(bid, ask):
            st.rest_quote = Quote("T", now - 600, now + 300, 100.0, bid, ask, 50, 50)
            st.rest_quote_ts = time.time()

        set_quote(0.52, 0.54)                   # bid barely above fair value: keep
        asyncio.run(bot.evaluate_once(st, time.time()))
        self.assertEqual(bot.ledger.holding("T", "paper")[0], 10)
        self.assertIn("hold", st.view)

        set_quote(0.75, 0.77)                   # market overpays for UP: sell everything
        asyncio.run(bot.evaluate_once(st, time.time()))
        self.assertEqual(bot.ledger.holding("T", "paper")[0], 0)
        row = bot.ledger.db.execute("SELECT result, pnl FROM trades").fetchone()
        self.assertEqual(row[0], "sold")
        self.assertGreater(row[1], 2.5)         # bought at 45c, sold at 75c
        self.assertIn("Sold 10 early", st.view["reason"])
        bot.ledger.db.close()
