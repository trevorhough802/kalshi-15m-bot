import math
import os
import random
import sqlite3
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
    led.db.execute("PRAGMA synchronous=OFF")   # one fsync per snapshot made these tests take minutes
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


BLEND = (0.0, 0.22, 0.79)


class PriorTest(unittest.TestCase):
    """Since 2026-12-14 22:00 the learner starts from the market blend and must beat it."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.dir.name, "bot.db")

    def tearDown(self):
        self.dir.cleanup()

    def rounds(self):
        db = sqlite3.connect(self.db)
        try:
            return db.execute("SELECT ticker, raw, learned, base FROM learner_rounds WHERE n>0 "
                              "ORDER BY close_ts, ticker").fetchall()
        finally:
            db.close()

    def expected_base(self, ticker, prior):
        db = sqlite3.connect(self.db)
        try:
            rows = db.execute("SELECT COALESCE(p_raw, p_model), yes_bid, yes_ask, result FROM snapshots "
                              "WHERE ticker=? ORDER BY ts", (ticker,)).fetchall()
        finally:
            db.close()
        y = 1 if rows[0][3] == "yes" else 0
        return sum((apply(prior, p, (b + a) / 2) - y) ** 2 for p, b, a, _ in rows) / len(rows)

    def test_prior_for_config(self):
        from kalshi_bot.config import Config
        self.assertTrue(Config().learner_prior_blend)
        self.assertEqual(L.prior_for(Config()), BLEND)
        self.assertEqual(L.prior_for(Config(learner_prior_blend=False)), L.PRIOR)
        self.assertEqual(L.prior_for(Config(market_blend_model=1.0, market_blend_mid=0.0)), L.PRIOR)

    def test_prior_matches_static_blend(self):
        from kalshi_bot.model import market_blend
        for p, b, a in ((0.8, 0.5, 0.52), (0.1, 0.3, 0.33), (0.97, 0.9, 0.95)):
            self.assertAlmostEqual(apply(BLEND, p, (b + a) / 2), market_blend(p, b, a, 0.22, 0.79), places=12)

    def test_fit_pulls_towards_prior(self):
        self.assertEqual(fit([], prior=BLEND), BLEND)
        pts = [(1.0, 0.5, 1, 1.0), (-1.0, -0.5, 0, 1.0)] * 3
        th = fit(pts, start=BLEND, ridge=1e6, prior=BLEND)
        for x, want in zip(th, BLEND):
            self.assertAlmostEqual(x, want, places=3)

    def test_base_is_the_blend_and_first_round_is_scored_by_it(self):
        simulate(self.db, 1, lambda t, r: sig(2 * t))
        Learner(self.db, prior=BLEND).update()
        for ticker, raw, learned, base in self.rounds():
            self.assertAlmostEqual(base, self.expected_base(ticker, BLEND), places=9)
            self.assertAlmostEqual(learned, base, places=9)      # nothing learned yet: it IS the blend
            self.assertNotAlmostEqual(raw, base, places=6)

    def test_judged_against_base_not_raw(self):
        simulate(self.db, 60, lambda t, r: sig(2.5 * t))
        lr = Learner(self.db, prior=BLEND)
        lr.update()
        rows = self.rounds()[-L.EVIDENCE_ROUNDS:]
        diff = sum(learned - base for _, _, learned, base in rows) / len(rows)
        self.assertAlmostEqual(lr.status["diff"], diff, places=9)
        self.assertEqual(lr.status["base_name"], "the model blended with the market price")
        # make the base unbeatable: the learner must stay off even though it beats the raw model
        db = sqlite3.connect(self.db)
        db.execute("UPDATE learner_rounds SET base = learned - 0.05")
        db.commit()
        db.close()
        lr = Learner(self.db, prior=BLEND)
        self.assertFalse(lr.active)
        self.assertGreater(lr.status["diff"], 0)

    def test_prior_change_rescores_rounds(self):
        simulate(self.db, 20, lambda t, r: sig(2 * t), seed=7)
        old = Learner(self.db)                    # v1.5.0 behaviour: prior = raw model
        old.update()
        for _, raw, _, base in self.rounds():
            self.assertAlmostEqual(base, raw, places=12)
        learned_before = [r[2] for r in self.rounds()]
        new = Learner(self.db, prior=BLEND)
        self.assertFalse(new.active)              # base not rescored yet: may not switch on
        self.assertEqual(new.update(), 0)         # no new rounds, but the rounds are rescored
        rows = self.rounds()
        for ticker, _, _, base in rows:
            self.assertAlmostEqual(base, self.expected_base(ticker, BLEND), places=9)
        self.assertEqual([r[2] for r in rows], learned_before)   # honest out-of-sample scores kept
        self.assertEqual(new.update(), 0)
        db = new._connect()
        try:
            self.assertEqual(new._stored_prior(db), new._prior_key())
        finally:
            db.close()

    def test_upgrades_v15_database(self):
        db = sqlite3.connect(self.db)
        db.execute("CREATE TABLE learner_rounds (ticker TEXT, grp TEXT, series TEXT, close_ts REAL, n INTEGER, "
                   "raw REAL, learned REAL, PRIMARY KEY (ticker, grp))")
        db.execute("INSERT INTO learner_rounds VALUES ('T','pooled','S',1.0,3,0.2,0.18)")
        db.commit()
        db.close()
        lr = Learner(self.db, prior=BLEND)
        self.assertEqual(lr.status["rounds"], 1)
        self.assertAlmostEqual(lr.status["diff"], -0.02, places=9)   # no base yet: vs the raw model
        self.assertFalse(lr.active)


if __name__ == "__main__":
    unittest.main()
