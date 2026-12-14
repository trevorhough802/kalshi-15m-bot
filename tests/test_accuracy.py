import os
import random
import tempfile
import unittest

from kalshi_bot.ledger import Ledger


def snap(led, ticker, close, tau, p, mid, mode="paper", series="KXBTC15M"):
    led.record_snapshot(ts=close - tau, mode=mode, series=series, ticker=ticker, close_ts=close, tau=tau,
                        spot=1, strike=1, sigma=0.5, p_model=p, yes_bid=mid - 0.01, yes_ask=mid + 0.01)


class Accuracy(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "bot.db")
        self.led = Ledger(self.path)

    def test_rounds_weigh_equally(self):
        # round A: 80 estimates, bot perfect; round B: 2 estimates, bot awful. Per-round scoring
        # gives each round the same weight; per-estimate scoring would let A swamp B.
        for k in range(80):
            snap(self.led, "A", 900, 800 - k, p=1.0, mid=0.5)
        for k in range(2):
            snap(self.led, "B", 1800, 800 - k, p=0.0, mid=0.5)
        self.led.settle_snapshots("A", "yes")
        self.led.settle_snapshots("B", "yes")
        c = self.led.calibration(("paper",))
        self.assertEqual((c["rounds"], c["n"]), (2, 82))
        self.assertAlmostEqual(c["model"], 0.5)        # (0 + 1) / 2
        self.assertAlmostEqual(c["market"], 0.25)

    def test_time_buckets_and_coins(self):
        for tau, p in ((700, 0.9), (400, 0.9), (100, 0.9), (30, 0.1)):
            snap(self.led, "A", 900, tau, p=p, mid=0.5)
        self.led.settle_snapshots("A", "yes")
        c = self.led.calibration(("paper",))
        by = {b["label"]: b for b in c["by_time"]}
        self.assertAlmostEqual(by["10-15 min left"]["model"], 0.01)
        self.assertAlmostEqual(by["Last minute"]["model"], 0.81)
        self.assertEqual([b["series"] for b in c["by_coin"]], ["KXBTC15M"])

    def test_same_window_coins_are_not_independent(self):
        # 4 coins x 30 windows: the uncertainty must reflect 30 windows, not 120 rounds
        rnd = random.Random(1)
        for w in range(30):
            shift = rnd.gauss(0, 0.2)                    # a market-wide move hits every coin
            for coin in ("KXBTC15M", "KXETH15M", "KXSOL15M", "KXXRP15M"):
                tk = f"{coin}-{w}"
                snap(self.led, tk, 900 * (w + 1), 300, p=min(.99, max(.01, .5 + shift)), mid=0.5, series=coin)
                self.led.settle_snapshots(tk, "yes")
        c = self.led.calibration(("paper",))
        self.assertEqual((c["rounds"], c["windows"]), (120, 30))
        # clustered se is about twice the naive per-round se when all 4 coins move together
        rows = self.led.db.execute("SELECT sbm/n - smk/n FROM round_scores WHERE bucket=0").fetchall()
        _, se_naive = self.led._rounds_stats([r[0] for r in rows])
        self.assertGreater(c["se"], 1.8 * se_naive)

    def test_pooling_and_demo_separation(self):
        snap(self.led, "A", 900, 300, p=0.9, mid=0.5, mode="paper")
        snap(self.led, "B", 1800, 300, p=0.9, mid=0.5, mode="live")
        snap(self.led, "C", 2700, 300, p=0.9, mid=0.5, mode="demo")
        for t in "ABC":
            self.led.settle_snapshots(t, "yes")
        self.assertEqual(self.led.calibration(("paper", "live"))["rounds"], 2)
        self.assertEqual(self.led.calibration(("demo",))["rounds"], 1)

    def test_backfill_and_fingerprint(self):
        snap(self.led, "A", 900, 300, p=0.9, mid=0.5)
        self.led.db.execute("UPDATE snapshots SET result='yes'")      # scored by an older version
        self.led.db.commit()
        self.led.db.close()
        led = Ledger(self.path)                                          # upgrade backfills scores
        self.assertEqual(led.calibration(("paper",))["rounds"], 1)
        v1 = led.scored_version(("paper",))
        snap(led, "B", 1800, 300, p=0.9, mid=0.5)
        self.assertEqual(led.scored_version(("paper",)), v1)            # unscored: no change
        led.settle_snapshots("B", "no")
        self.assertNotEqual(led.scored_version(("paper",)), v1)

    def test_settle_scores_trades_rounds_too(self):
        snap(self.led, "A", 900, 300, p=0.9, mid=0.5)
        self.led.settle("A", "yes")
        self.assertEqual(self.led.calibration(("paper",))["rounds"], 1)


if __name__ == "__main__":
    unittest.main()
