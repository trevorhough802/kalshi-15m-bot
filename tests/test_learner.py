import math
import os
import random
import tempfile
import unittest

from kalshi_bot import learner as L
from kalshi_bot.learner import Learner, apply, features, fit
from kalshi_bot.ledger import Ledger


def sig(z):
    return 1 / (1 + math.exp(-z))


def simulate(db_path, windows, raw_of, mode="paper", seed=1, start=1_700_000_000):
    """Settled rounds: 4 coins per 15-minute window, 8 estimates per round.

    raw_of(true_logit, rng) -> the raw model's probability; the market sees the truth with noise.
    """
    rng = random.Random(seed)
    led = Ledger(db_path)
    for w in range(windows):
        close = start + 900 * (w + 1)
        for coin in ("BTC", "ETH", "SOL", "XRP"):
            ticker = f"KX{coin}15M-{close}"
            base = rng.gauss(0, 1.2)
            y = rng.random() < sig(base)
            for k in range(8):
                lt = base + rng.gauss(0, 0.2)
                mid = min(max(sig(lt + rng.gauss(0, 0.6)), 0.03), 0.97)
                led.record_snapshot(ts=close - 800 + k * 90, mode=mode, series=f"KX{coin}15M", ticker=ticker,
                                    close_ts=close, tau=800 - k * 90, spot=1, strike=1, sigma=0.001,
                                    p_model=raw_of(lt, rng), p_raw=raw_of(lt, rng),
                                    yes_bid=mid - 0.01, yes_ask=mid + 0.01)
            led.settle_snapshots(ticker, "yes" if y else "no")
    led.db.close()


class FitTest(unittest.TestCase):
    def test_recovers_overconfidence(self):
        rng = random.Random(3)
        pts = []
        for _ in range(6000):
            t = rng.gauss(0, 1.5)
            p_raw = sig(2 * t)                     # twice as confident as it should be
            mid = sig(t + rng.gauss(0, 1.0))
            y = 1 if rng.random() < sig(t) else 0
            _, x1, x2 = features(p_raw, mid)
            pts.append((x1, x2, y, 1.0))
        a, b, c = fit(pts)
        self.assertAlmostEqual(a, 0, delta=0.15)
        self.assertLess(b, 0.75)                   # shrinks the overconfident model
        self.assertAlmostEqual(2 * b + c, 1.0, delta=0.2)   # ...to the true strength of the signal

    def test_no_data_is_no_correction(self):
        self.assertEqual(fit([]), L.PRIOR)
        self.assertAlmostEqual(apply(L.PRIOR, 0.73, 0.4), 0.73, places=6)

    def test_bounded(self):
        pts = [(5.0, 0.0, 0, 1.0)] * 200 + [(-5.0, 0.0, 1, 1.0)] * 200   # model always wrong
        a, b, c = fit(pts, ridge=0.01)
        self.assertGreaterEqual(b, L.BOUNDS[1][0])


class LearnerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.dir.name, "bot.db")

    def tearDown(self):
        self.dir.cleanup()

    def test_switches_on_only_when_proven(self):
        # an overconfident raw model: the correction should prove itself and switch on
        simulate(self.db, 60, lambda t, r: sig(2.5 * t))
        lr = Learner(self.db)
        lr.update()
        st = lr.status
        self.assertEqual(st["total_rounds"], 240)
        self.assertTrue(lr.active, st)
        self.assertGreater(st["gain"], 0)
        self.assertNotAlmostEqual(lr.adjust(0.9, 0.6, 0.62), 0.9, places=3)

    def test_stays_off_when_raw_model_is_right(self):
        # a well-calibrated raw model: nothing to correct, so it must not take over
        simulate(self.db, 60, lambda t, r: sig(t))
        lr = Learner(self.db)
        lr.update()
        self.assertFalse(lr.active, lr.status)
        self.assertEqual(lr.adjust(0.9, 0.6, 0.62), 0.9)

    def test_needs_minimum_rounds(self):
        simulate(self.db, 8, lambda t, r: sig(3 * t))           # 32 rounds < MIN_ROUNDS
        lr = Learner(self.db)
        lr.update()
        self.assertFalse(lr.active)
        self.assertEqual(lr.status["rounds"], 32)

    def test_scored_before_learning(self):
        # the very first round is judged with no correction at all: no peeking at its result
        simulate(self.db, 1, lambda t, r: sig(2 * t))
        lr = Learner(self.db)
        lr.update()
        db = lr._connect()
        rows = db.execute("SELECT raw, learned FROM learner_rounds").fetchall()
        db.close()
        for raw, learned in rows:
            self.assertAlmostEqual(raw, learned, places=9)

    def test_incremental_and_idempotent(self):
        simulate(self.db, 20, lambda t, r: sig(2 * t), seed=4)
        lr = Learner(self.db)
        self.assertEqual(lr.update(), 80)
        self.assertEqual(lr.update(), 0)                         # nothing new: nothing done
        simulate(self.db, 1, lambda t, r: sig(2 * t), seed=5, start=1_800_000_000)
        self.assertEqual(lr.update(), 4)

    def test_groups_kept_apart(self):
        simulate(self.db, 20, lambda t, r: sig(2 * t), mode="demo")
        self.assertEqual(Learner(self.db, "pooled").update(), 0)
        self.assertEqual(Learner(self.db, "demo").update(), 80)

    def test_inactive_and_one_sided_pass_through(self):
        simulate(self.db, 60, lambda t, r: sig(2.5 * t))
        lr = Learner(self.db)
        lr.update()
        self.assertTrue(lr.active)
        self.assertEqual(lr.adjust(0.8, 0.0, 0.5), 0.8)          # no bid: raw model
        lr.active = False
        self.assertEqual(lr.adjust(0.8, 0.5, 0.52), 0.8)


if __name__ == "__main__":
    unittest.main()
