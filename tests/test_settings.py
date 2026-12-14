import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kalshi_bot import settings as S  # noqa: E402


class SettingsTests(unittest.TestCase):
    def test_practice_without_key(self):
        s = dict(S.DEFAULTS)
        cfg = S.to_config(s)
        self.assertEqual((cfg.mode, cfg.env, cfg.key_id), ("paper", "prod", None))
        self.assertEqual(cfg.max_cost_per_market, 25.0)
        self.assertIsInstance(cfg.max_contracts_per_order, int)

    def test_real_needs_key(self):
        s = dict(S.DEFAULTS, mode="real")
        with self.assertRaises(ValueError):
            S.to_config(s)

    def test_limits_carry_over(self):
        s = dict(S.DEFAULTS, **S.PRESETS["Cautious"])
        cfg = S.to_config(s)
        self.assertEqual((cfg.max_cost_per_window, cfg.min_edge), (25.0, 0.06))


if __name__ == "__main__":
    unittest.main()
