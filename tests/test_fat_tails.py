import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from kalshi_bot.config import Config  # noqa: E402
from kalshi_bot.model import prob_yes, t4_cdf, unit_t4_cdf  # noqa: E402
import backtest  # noqa: E402

SIG = 0.5 / (365 * 86400) ** 0.5


class FatTailTests(unittest.TestCase):
    def test_t4_cdf_matches_numeric_integral(self):
        pdf = lambda t: 0.375 * (1 + t * t / 4) ** -2.5
        for x in (-3.0, -1.0, 0.0, 0.7, 2.5):
            n, lo = 20000, -200.0
            h = (x - lo) / n
            total = sum(pdf(lo + (i + 0.5) * h) for i in range(n)) * h
            self.assertAlmostEqual(t4_cdf(x), total, places=3)

    def test_symmetry_and_unit_variance_scaling(self):
        self.assertAlmostEqual(unit_t4_cdf(0.0), 0.5)
        self.assertAlmostEqual(unit_t4_cdf(1.3) + unit_t4_cdf(-1.3), 1.0)

    def test_default_on_and_off_matches_normal(self):
        self.assertTrue(Config().fat_tails)
        off = prob_yes(100_100, 100_000, 600, SIG, fat_tails=False)
        on = prob_yes(100_100, 100_000, 600, SIG, fat_tails=True)
        self.assertNotEqual(off, on)
        self.assertAlmostEqual(prob_yes(100_000, 100_000, 600, SIG, fat_tails=True), 0.5, places=6)

    def test_realized_minute_keeps_normal(self):
        a = prob_yes(100_000, 100_000, 30, SIG, realized_avg=100_005, fat_tails=True)
        b = prob_yes(100_000, 100_000, 30, SIG, realized_avg=100_005, fat_tails=False)
        self.assertEqual(a, b)

    def test_metrics(self):
        self.assertAlmostEqual(backtest.brier([1.0, 0.0], [1, 1]), 0.5)
        self.assertAlmostEqual(backtest.logloss([0.5], [1]), math.log(2))


if __name__ == "__main__":
    unittest.main()
