import math
import unittest

from kalshi_bot.model import norm_cdf, prob_yes, std_cdf, student_t_cdf
from kalshi_bot.spot import ewma_sigma
from tools import backtest as bt


class StudentT(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(student_t_cdf(1.0, 4), 0.81305, places=5)
        self.assertAlmostEqual(student_t_cdf(-2.0, 3), 0.06966, places=5)
        self.assertAlmostEqual(student_t_cdf(0.0, 5), 0.5)

    def test_large_df_is_normal(self):
        for z in (-2.5, -1.0, 0.3, 1.7):
            self.assertAlmostEqual(std_cdf(z, 2000.0), norm_cdf(z), places=3)

    def test_unit_variance_scaling_fattens_tails_only(self):
        # same variance: more probability far out, less in the shoulders
        self.assertGreater(1 - std_cdf(3.0, 4.0), 1 - norm_cdf(3.0))
        self.assertLess(1 - std_cdf(1.0, 4.0), 1 - norm_cdf(1.0))

    def test_prob_yes_default_unchanged(self):
        args = (100.0, 100.05, 300.0, 1e-4)
        self.assertEqual(prob_yes(*args), prob_yes(*args, tail_df=0.0))
        self.assertNotEqual(prob_yes(*args), prob_yes(*args, tail_df=4.0))
        self.assertAlmostEqual(prob_yes(100.0, 100.0, 300.0, 1e-4, tail_df=4.0), 0.5)


class Harness(unittest.TestCase):
    def test_ewma_sigma(self):
        self.assertIsNone(ewma_sigma([100.0] * 5))
        closes = [100.0 * math.exp(0.001 * (-1) ** k) for k in range(40)]
        self.assertAlmostEqual(ewma_sigma(closes), 0.002 / math.sqrt(60), places=6)
        self.assertEqual(ewma_sigma([100.0] * 40, floor=1e-5), 1e-5)

    def test_no_lookahead(self):
        s = bt.Series1m.build({0: 1.0, 60: 2.0, 180: 4.0})
        self.assertEqual(s.closes, [1.0, 2.0, 2.0, 4.0])        # gap carried forward
        # at t=120 only the candles starting at 0 and 60 have finished
        self.assertEqual(s.upto(120), 1)
        self.assertEqual(s.upto(119), 0)
        self.assertEqual(s.upto(30), -1)

    def test_split_is_chronological(self):
        rows = [bt.Row("S", f"T{k}", k * 900, 60, 1, 1, 0, 0, None) for k in range(10)]
        train, test = bt.split(rows)
        self.assertEqual(len(train), 7)
        self.assertLess(max(r.close_ts for r in train), min(r.close_ts for r in test))

    def test_scores(self):
        self.assertAlmostEqual(bt.brier([1.0, 0.0, 0.5], [1, 0, 1]), 0.25 / 3)
        self.assertAlmostEqual(bt.logloss([0.5, 0.5], [1, 0]), math.log(2))
        self.assertLess(bt.logloss([1.0], [0]), 10)              # clipped, never infinite
        cal = bt.calibration([0.05, 0.15, 0.95, 1.0], [0, 1, 1, 1])
        self.assertEqual([c[1] for c in cal], [1, 1, 2])
        self.assertAlmostEqual(bt.ece([0.9, 0.9], [1, 1]), 0.1)

    def test_predict_matches_model(self):
        closes = [100.0 + 0.05 * ((k * 7) % 5) for k in range(200)]
        bars = {"S": bt.Series1m(0, closes)}
        r = bt.Row("S", "T", 0, 300, 100.1, 100.0, 150, 1, None)
        p = bt.Params()
        sig = bt.sigma_at(bars["S"], 150, p) * p.vol_multiplier
        self.assertAlmostEqual(bt.predict(r, bars, p), prob_yes(100.0, 100.1, 300.0, sig, None, p.basis_bps, tail_df=p.tail_df))


class Defaults(unittest.TestCase):
    def test_backtested_defaults_reach_the_bot(self):
        from kalshi_bot.config import Config
        from kalshi_bot import settings
        self.assertEqual((Config().vol_multiplier, Config().tail_df), (1.0, 10.0))
        self.assertEqual(settings.DEFAULTS["vol_multiplier"], 1.0)
        self.assertEqual((bt.Params().vol_multiplier, bt.Params().tail_df), (1.0, 10.0))


if __name__ == "__main__":
    unittest.main()
