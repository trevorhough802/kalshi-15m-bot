import unittest
from kalshi_bot.model import norm_cdf, student_t_cdf, unit_var_cdf, prob_yes
from kalshi_bot.config import Config


class FatTailTests(unittest.TestCase):
    def test_t_cdf_known_values(self):
        self.assertAlmostEqual(student_t_cdf(0.0, 4), 0.5, places=9)
        self.assertAlmostEqual(student_t_cdf(2.776445, 4), 0.975, places=4)
        self.assertAlmostEqual(student_t_cdf(-2.776445, 4), 0.025, places=4)
        self.assertAlmostEqual(student_t_cdf(1.0, 1000), norm_cdf(1.0), places=3)

    def test_unit_variance_scaling_and_fallback(self):
        self.assertEqual(unit_var_cdf(1.3, None), norm_cdf(1.3))
        self.assertAlmostEqual(unit_var_cdf(0.0, 4), 0.5)
        # fatter tails: far-out events are more likely than under the normal
        self.assertGreater(unit_var_cdf(-4.0, 4), norm_cdf(-4.0))

    def test_prob_yes_tail_df(self):
        base = prob_yes(100.0, 100.0, 300, 1e-4)
        self.assertAlmostEqual(base, prob_yes(100.0, 100.0, 300, 1e-4, tail_df=4), places=6)
        far_n = prob_yes(100.0, 100.5, 300, 1e-4)
        far_t = prob_yes(100.0, 100.5, 300, 1e-4, tail_df=4)
        self.assertGreater(far_t, far_n)  # less overconfident in the tail
        self.assertEqual(prob_yes(100.0, 100.5, 300, 1e-4, tail_df=None), far_n)

    def test_default_on(self):
        self.assertEqual(Config().tail_df, 4.0)


if __name__ == "__main__":
    unittest.main()
