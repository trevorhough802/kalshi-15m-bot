import math
import unittest

from kalshi_bot.model import norm_cdf, prob_yes, std_cdf, student_t_cdf
from kalshi_bot.config import Config
from kalshi_bot.spot import PARKINSON_K, VolEstimator, blended_sigma, ewma_sigma, long_run_sigma, minute_variances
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


class LongRunVolBlend(unittest.TestCase):
    def setUp(self):
        # 200 calm minutes (0.1% moves) then 90 wild ones (0.4% moves)
        self.closes, px = [], 100.0
        for k in range(291):
            px *= math.exp((0.001 if k < 200 else 0.004) * (-1) ** k)
            self.closes.append(px)

    def test_off_by_default_equals_ewma(self):
        self.assertEqual(Config.vol_long_weight, 0.0)
        self.assertEqual(blended_sigma(self.closes), ewma_sigma(self.closes[-90:]))

    def test_long_run_sigma(self):
        self.assertIsNone(long_run_sigma([100.0] * 5))
        closes = [100.0 * math.exp(0.002 * (-1) ** k) for k in range(50)]
        self.assertAlmostEqual(long_run_sigma(closes), 0.004 / math.sqrt(60), places=9)

    def test_blend_pulls_toward_long_run(self):
        ew = blended_sigma(self.closes)
        lr = long_run_sigma(self.closes[-241:])
        mixed = blended_sigma(self.closes, long_weight=0.3, long_min=240)
        self.assertLess(lr, ew)
        self.assertTrue(lr < mixed < ew)
        self.assertAlmostEqual(mixed, math.sqrt(0.7 * ew ** 2 + 0.3 * lr ** 2), places=12)

    def test_floor_and_short_history(self):
        self.assertIsNone(blended_sigma([100.0] * 5, long_weight=0.3))
        self.assertEqual(blended_sigma([100.0] * 300, floor=1e-5, long_weight=0.3), 1e-5)

    def test_backtest_uses_long_window(self):
        s = bt.Series1m(0, self.closes)
        p0, p1 = bt.Params(), bt.Params(vol_long_weight=0.3, vol_long_min=240)
        self.assertAlmostEqual(bt.sigma_at(s, 290, p0), blended_sigma(self.closes, floor=0.2 / math.sqrt(bt.SEC_PER_YEAR)))
        self.assertLess(bt.sigma_at(s, 290, p1), bt.sigma_at(s, 290, p0))



class RangeVol(unittest.TestCase):
    """Candle high/low (Parkinson) variance mixed into the EWMA, Config.vol_range_weight."""

    def setUp(self):
        self.closes = [100.0 * math.exp(0.001 * (-1) ** k) for k in range(120)]
        self.highs = [c * math.exp(0.002) for c in self.closes]     # ln(H/L) = 0.004 every minute
        self.lows = [c * math.exp(-0.002) for c in self.closes]

    def test_off_by_default_and_without_ranges(self):
        self.assertEqual(Config.vol_range_weight, 0.0)
        self.assertEqual(VolEstimator("BTC-USD").range_weight, 0.0)
        base = ewma_sigma(self.closes)
        self.assertEqual(ewma_sigma(self.closes, highs=self.highs, lows=self.lows), base)
        self.assertEqual(ewma_sigma(self.closes, range_weight=0.5), base)            # no highs/lows: ignored
        self.assertEqual(blended_sigma(self.closes, highs=self.highs, lows=self.lows), blended_sigma(self.closes))

    def test_minute_variances_mix(self):
        r2, pk = 0.002 ** 2, PARKINSON_K * 0.004 ** 2
        vs = minute_variances(self.closes[:3], self.highs[:3], self.lows[:3], 0.25)
        self.assertEqual(len(vs), 2)
        for v in vs:
            self.assertAlmostEqual(v, 0.75 * r2 + 0.25 * pk, places=15)
        # a bad candle (high < low) falls back to the squared return
        self.assertAlmostEqual(minute_variances([100.0, 101.0], [0, 99.0], [0, 100.0], 1.0)[0],
                               math.log(1.01) ** 2, places=15)

    def test_full_range_weight_is_parkinson(self):
        got = ewma_sigma(self.closes, highs=self.highs, lows=self.lows, range_weight=1.0)
        self.assertAlmostEqual(got, math.sqrt(PARKINSON_K * 0.004 ** 2 / 60.0), places=12)

    def test_backtest_passes_ranges(self):
        s = bt.Series1m(0, list(self.closes))
        s.set_ranges({60 * k: h for k, h in enumerate(self.highs)},
                     {60 * k: lo for k, lo in enumerate(self.lows) if k != 50})   # minute 50: no candle
        self.assertEqual(s.lows[50], self.closes[50])
        p0, p1 = bt.Params(), bt.Params(vol_range_weight=0.5)
        self.assertEqual(bt.sigma_at(s, 119, p0), bt.sigma_at(bt.Series1m(0, list(self.closes)), 119, p0))
        floor = 0.2 / math.sqrt(bt.SEC_PER_YEAR)
        self.assertAlmostEqual(bt.sigma_at(s, 119, p1),
                               blended_sigma(self.closes, floor=floor, highs=s.highs, lows=s.lows, range_weight=0.5))
        self.assertNotEqual(bt.sigma_at(s, 119, p1), bt.sigma_at(s, 119, p0))


class LearnedBasis(unittest.TestCase):
    def test_learned_bias_no_lookahead_and_shrinkage(self):
        s = bt.Series1m.build({0: 1.0, 60: 1.0})
        s.set_gaps([(1800, 4.0), (900, 2.0)])                 # unsorted in, sorted inside
        self.assertEqual(s.learned_bias(900, 100, 0.0), 0.0)  # result not known until 60 s after close
        self.assertAlmostEqual(s.learned_bias(960, 100, 0.0), 2.0)
        self.assertAlmostEqual(s.learned_bias(1860, 100, 0.0), 3.0)
        self.assertAlmostEqual(s.learned_bias(1860, 1, 0.0), 4.0)    # window keeps only the latest
        self.assertAlmostEqual(s.learned_bias(1860, 100, 2.0), 1.5)  # n/(n+prior) = 1/2

    def test_feed_gaps_sign_matches_ledger(self):
        avgs = bt.Series1m.build({0: 100.0, 60: 100.01})
        m = {"close_ts": 120, "settle": 100.0}
        (ts, bps), = bt.feed_gaps([m], avgs)
        self.assertEqual(ts, 120)
        self.assertAlmostEqual(bps, 1.0)                       # feed above settlement = positive, like record_basis
        self.assertEqual(bt.feed_gaps([dict(m, settle=None)], avgs), [])

    def test_predict_removes_bias(self):
        s = bt.Series1m.build({k * 60: 100.0 for k in range(200)})
        s.set_gaps([(60, 10.0)])
        r = bt.Row("S", "T", 12000, 60, 100.0, 100.0, 150, 1, None)
        on = bt.predict(r, {"S": s}, bt.Params(basis_prior_n=0.0))
        off = bt.predict(r, {"S": s}, bt.Params(learn_basis=False))
        self.assertAlmostEqual(off, 0.5, places=6)
        self.assertLess(on, 0.5)                               # feed reads high -> true price lower

    def test_config_window_default(self):
        self.assertEqual(Config().basis_window, 100)
        self.assertEqual(bt.Params().basis_window, Config().basis_window)
        self.assertEqual(Config().basis_halflife, 0.0)          # 2026-12-14 23:00 test: not adopted
        self.assertEqual(bt.Params().basis_halflife, Config().basis_halflife)

    def test_learned_bias_halflife_matches_ledger(self):
        from kalshi_bot.ledger import gap_mean
        s = bt.Series1m.build({0: 1.0, 60: 1.0})
        s.set_gaps([(900, 2.0), (1800, 4.0), (2700, -1.0)])
        self.assertAlmostEqual(s.learned_bias(2760, 100, 0.0, halflife=1.0), gap_mean([-1.0, 4.0, 2.0], 1.0))
        self.assertAlmostEqual(s.learned_bias(2760, 2, 0.0, halflife=1.0), gap_mean([-1.0, 4.0], 1.0))
        self.assertAlmostEqual(s.learned_bias(1860, 100, 0.0, halflife=1.0), gap_mean([4.0, 2.0], 1.0))
        self.assertAlmostEqual(s.learned_bias(2760, 100, 0.0), 5.0 / 3)          # halflife 0 = plain mean
        s.set_gaps([(900, 3.0)])                                                  # cache is reset
        self.assertAlmostEqual(s.learned_bias(2760, 100, 0.0, halflife=1.0), 3.0)


class NearCloseVolScale(unittest.TestCase):
    def test_ramp(self):
        from kalshi_bot.model import horizon_vol_scale as h
        self.assertEqual(h(600, 0.85), 1.0)
        self.assertEqual(h(300, 0.85), 1.0)
        self.assertAlmostEqual(h(210, 0.85), 0.925)
        self.assertEqual(h(120, 0.85), 0.85)
        self.assertEqual(h(5, 0.85), 0.85)
        self.assertEqual(h(60, 1.0), 1.0)                 # 1.0 = off at every horizon

    def test_default_and_backtest_follow_config(self):
        self.assertEqual(Config().vol_multiplier_short, 0.85)
        self.assertEqual(bt.Params().vol_multiplier_short, Config().vol_multiplier_short)
        self.assertEqual(bt.VARIANTS["noshort"].vol_multiplier_short, 1.0)

    def test_predict_scales_sigma_near_close(self):
        closes = [100.0 + 0.05 * ((k * 7) % 5) for k in range(200)]
        bars = {"S": bt.Series1m(0, closes)}
        r = bt.Row("S", "T", 0, 60, 100.1, 100.0, 150, 1, None)
        p = bt.Params(learn_basis=False)
        sig = bt.sigma_at(bars["S"], 150, p) * p.vol_multiplier * 0.85
        self.assertAlmostEqual(bt.predict(r, bars, p),
                               prob_yes(100.0, 100.1, 60.0, sig, None, p.basis_bps, tail_df=p.tail_df))

    def test_bot_uses_the_scale(self):
        import asyncio
        import os
        import tempfile
        import time
        from kalshi_bot.bot import Bot
        from kalshi_bot.strategy import Quote

        def p_for(short):
            cfg = Config(mode="paper", db_path=os.path.join(tempfile.mkdtemp(), "e.db"),
                         series={"KXBTC15M": "BTC-USD"}, quiet_times_et="", self_learn=False,
                         learn_basis=False, vol_multiplier_short=short, min_edge=0.99,
                         market_blend_model=1.0, market_blend_mid=0.0)
            bot = Bot(cfg)
            st = bot.states["KXBTC15M"]
            now = time.time()
            st.vol.sigma = 1e-4
            st.spot.set(100.05)
            st.ticker = "T"
            st.rest_quote = Quote("T", now - 800, now + 100, 100.0, 0.50, 0.52, 50, 50)
            st.rest_quote_ts = time.time()
            asyncio.run(bot.evaluate_once(st, time.time()))
            bot.ledger.db.close()
            return st.view["p"]

        self.assertGreater(p_for(0.85), p_for(1.0) + 0.01)   # tighter vol near close: more confident


class MarketBlend(unittest.TestCase):
    def test_off_and_one_sided_pass_through(self):
        from kalshi_bot.model import market_blend
        self.assertEqual(market_blend(0.8, 0.5, 0.52, 1.0, 0.0), 0.8)        # off
        self.assertEqual(market_blend(0.8, 0.0, 0.52, 0.22, 0.79), 0.8)      # no bid
        self.assertEqual(market_blend(0.8, 0.5, 1.0, 0.22, 0.79), 0.8)       # no ask

    def test_matches_learner_form(self):
        from kalshi_bot import learner
        from kalshi_bot.model import market_blend
        for p, bid, ask in ((0.8, 0.5, 0.52), (0.1, 0.2, 0.25), (0.999, 0.9, 0.95)):
            self.assertAlmostEqual(market_blend(p, bid, ask, 0.22, 0.79),
                                   learner.apply((0.0, 0.22, 0.79), p, (bid + ask) / 2))

    def test_pulls_towards_market(self):
        from kalshi_bot.model import market_blend
        q = market_blend(0.8, 0.5, 0.52, 0.22, 0.79)
        self.assertTrue(0.51 < q < 0.8)
        self.assertAlmostEqual(market_blend(0.5, 0.49, 0.51, 0.22, 0.79), 0.5)

    def test_defaults_and_variants(self):
        c = Config()
        self.assertEqual((c.market_blend_model, c.market_blend_mid), (0.22, 0.79))
        p = bt.Params()
        self.assertEqual((p.market_blend_model, p.market_blend_mid), (0.22, 0.79))
        self.assertEqual((bt.VARIANTS["noblend"].market_blend_model, bt.VARIANTS["noblend"].market_blend_mid), (1.0, 0.0))

    def test_backtest_blends_only_quoted_rows(self):
        p = bt.Params()
        quoted = bt.Row("S", "T", 0, 300, 100.0, 100.0, 150, 1, 0.5)
        bare = bt.Row("S", "T", 0, 300, 100.0, 100.0, 150, 1, None)
        self.assertEqual(bt.blended(bare, 0.8, p), 0.8)
        self.assertLess(bt.blended(quoted, 0.8, p), 0.6)

    def test_learner_fallback(self):
        import os
        import tempfile
        from kalshi_bot.learner import Learner
        lr = Learner(os.path.join(tempfile.mkdtemp(), "f.db"))
        self.assertFalse(lr.active)
        self.assertEqual(lr.adjust(0.8, 0.5, 0.52), 0.8)
        self.assertEqual(lr.adjust(0.8, 0.5, 0.52, lambda p, b, a: 0.6), 0.6)
        lr.params, lr.active = (0.0, 1.0, 0.0), True
        self.assertAlmostEqual(lr.adjust(0.8, 0.5, 0.52, lambda p, b, a: 0.6), 0.8)   # proven learner wins

    def test_bot_uses_blend(self):
        import asyncio
        import os
        import tempfile
        import time
        from kalshi_bot.bot import Bot
        from kalshi_bot.strategy import Quote

        def p_for(mid_w):
            cfg = Config(mode="paper", db_path=os.path.join(tempfile.mkdtemp(), "b.db"),
                         series={"KXBTC15M": "BTC-USD"}, quiet_times_et="", self_learn=False,
                         learn_basis=False, min_edge=0.99,
                         market_blend_model=1.0 if mid_w == 0 else 0.22, market_blend_mid=mid_w)
            bot = Bot(cfg)
            st = bot.states["KXBTC15M"]
            now = time.time()
            st.vol.sigma = 1e-4
            st.spot.set(100.05)
            st.ticker = "T"
            st.rest_quote = Quote("T", now - 800, now + 400, 100.0, 0.50, 0.52, 50, 50)
            st.rest_quote_ts = time.time()
            asyncio.run(bot.evaluate_once(st, time.time()))
            bot.ledger.db.close()
            return st.view["p"]

        self.assertGreater(p_for(0.0), p_for(0.79) + 0.05)   # blended towards the 51c mid


try:
    import numpy  # noqa: F401  (the backtest's learner replay uses numpy; the bot itself doesn't)
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class LearnerReplay(unittest.TestCase):
    def _rows(self, n_win=80):
        rows, raw = [], []
        for w in range(n_win):
            y = w % 2
            for tau in (600, 300):
                rows.append(bt.Row("S", f"T{w}", 900 * (w + 1), tau, 100.0, 100.0, 150, y, 0.8 if y else 0.2))
                raw.append(0.5)
        return rows, raw

    def test_first_window_is_not_adjusted(self):
        rows, raw = self._rows()
        ps, _ = bt.simulate_learner(rows, raw, always_on=True)
        self.assertEqual(ps[:2], [0.5, 0.5])                 # nothing learned before the first result

    def test_learns_informative_mid_and_switches_on(self):
        rows, raw = self._rows()
        ps, info = bt.simulate_learner(rows, raw)
        self.assertTrue(info["active_at_end"])
        self.assertGreater(info["params"][2], 0.3)
        self.assertGreater(ps[-1], 0.6)                      # last round went UP (w=79)

    def test_fallback_used_while_inactive(self):
        rows, raw = self._rows(3)
        ps, info = bt.simulate_learner(rows, raw, fallback=lambda r, x: 0.42)
        self.assertFalse(info["active_at_end"])
        self.assertEqual(set(ps), {0.42})

    def test_numpy_fit_matches_learner(self):
        from kalshi_bot import learner
        import numpy as np
        pts = [(0.5 * k % 3 - 1, (k * 0.37) % 2 - 1, k % 2, 1.0) for k in range(200)]
        a = np.array(pts, dtype=float)
        mine = bt._fit_np(a[:, 0], a[:, 1], a[:, 2], a[:, 3], learner.PRIOR, learner.RIDGE)
        for x, y in zip(mine, learner.fit(pts)):
            self.assertAlmostEqual(x, y, places=6)


class ForwardTest(unittest.TestCase):
    """--since: score only rounds after a date, with no train/held-out split."""

    def _data(self):
        closes = [100.0 + 0.05 * ((k * 7) % 5) for k in range(400)]
        bars = {"S": bt.Series1m(0, closes)}
        rows = [bt.Row("S", f"T{k}", 86400 + 900 * k, 300, 100.0, 100.0, 150 + k, k % 2, 0.6 if k % 3 else None)
                for k in range(20)]
        return rows, bars

    def test_forward_rows_filter(self):
        rows, _ = self._data()
        since = 86400 + 900 * 12
        fwd = bt.forward_rows(rows, since)
        self.assertEqual(len(fwd), 8)
        self.assertTrue(all(r.close_ts >= since for r in fwd))

    def test_main_since_scores_each_variant_on_forward_rows_only(self):
        import contextlib, io
        from unittest import mock
        rows, bars = self._data()
        since = "1970-01-02"                                  # 86400: every row
        out = io.StringIO()
        with mock.patch.object(bt, "load", return_value=(rows, bars)), contextlib.redirect_stdout(out):
            bt.main(["--since", since, "--compare", "current", "noblend"])
        text = out.getvalue()
        self.assertIn("forward (closing on/after 1970-01-02): 20", text)
        self.assertIn("== current model, forward: n=20", text)
        self.assertIn("== noblend model, forward: n=20", text)
        self.assertNotIn("held-out", text)
        expected = bt.evaluate(rows, bars, bt.VARIANTS["noblend"])["brier"]
        self.assertIn(f"noblend model, forward: n=20  Brier {expected:.5f}", text)


class FitBlend(unittest.TestCase):
    def _rows(self, wm, wx, n=4000):
        import random
        rng = random.Random(7)
        rows, raw = [], []
        for k in range(n):
            zm, zx = rng.gauss(0, 1.5), rng.gauss(0, 1.5)
            q = 1 / (1 + math.exp(-(wm * zm + wx * zx)))
            p, mid = 1 / (1 + math.exp(-zm)), 1 / (1 + math.exp(-zx))
            rows.append(bt.Row("KXBTC15M", f"T{k}", k, 60, 1.0, 1.0, 0, int(rng.random() < q), mid))
            raw.append(p)
        return rows, raw

    def test_recovers_known_weights(self):
        rows, raw = self._rows(0.3, 0.8)
        wm, wx = bt.fit_blend(rows, raw)
        self.assertAlmostEqual(wm, 0.3, delta=0.1)
        self.assertAlmostEqual(wx, 0.8, delta=0.1)

    def test_skips_unquoted_rows_and_empty(self):
        rows, raw = self._rows(0.3, 0.8, n=500)
        base = bt.fit_blend(rows, raw)
        extra = [bt.Row("KXBTC15M", "U", 0, 60, 1.0, 1.0, 0, 1, None)] * 50
        self.assertEqual(bt.fit_blend(rows + extra, raw + [0.99] * 50), base)
        self.assertEqual(bt.fit_blend(extra, [0.5] * 50), (1.0, 0.0))

    def test_fitted_weights_reproduce_blend_form(self):
        rows, raw = self._rows(0.3, 0.8, n=500)
        wm, wx = bt.fit_blend(rows, raw)
        p = bt.Params(market_blend_model=wm, market_blend_mid=wx)
        ps = [bt.blended(r, x, p) for r, x in zip(rows, raw)]
        worse = bt.Params(market_blend_model=wm + 0.2, market_blend_mid=wx - 0.2)
        ys = [r.y for r in rows]
        self.assertLess(bt.logloss(ps, ys), bt.logloss([bt.blended(r, x, worse) for r, x in zip(rows, raw)], ys))


class BlendReversion(unittest.TestCase):
    def test_reversion_spot(self):
        from kalshi_bot.model import reversion_spot
        self.assertEqual(reversion_spot(101.0, 100.0, 900.0, 0.0, 600.0), 101.0)     # off
        self.assertEqual(reversion_spot(101.0, None, 900.0, -0.5, 600.0), 101.0)     # no history
        up = reversion_spot(101.0, 100.0, 900.0, -0.5, 600.0)
        self.assertLess(up, 101.0)                                                   # leans against a rise
        self.assertGreater(reversion_spot(99.0, 100.0, 900.0, -0.5, 600.0), 99.0)    # and against a fall
        # drift horizon: 540 s to the window + 30 s (half the window)
        self.assertAlmostEqual(up, 101.0 * math.exp(-0.5 * math.log(1.01) / 900.0 * 570.0))
        self.assertAlmostEqual(reversion_spot(101.0, 100.0, 900.0, -0.5, 30.0),
                               101.0 * math.exp(-0.5 * math.log(1.01) / 900.0 * 15.0))

    def test_price_at(self):
        from kalshi_bot.feeds import SpotState
        s = SpotState()
        s.secs.extend([(1000, 1.0), (1010, 2.0), (1100, 3.0)])
        self.assertEqual(s.price_at(1005), 1.0)
        self.assertEqual(s.price_at(1010), 2.0)
        self.assertIsNone(s.price_at(1090))       # last point 80 s old: too stale
        self.assertIsNone(s.price_at(999))        # before the history
        self.assertEqual(s.price_at(1200, tol_s=200), 3.0)

    def test_harness_applies_only_with_a_quote(self):
        s = bt.Series1m(0, [100.0] * 30 + [101.0] * 30)
        bars = {"KXBTC15M": s}
        mk = lambda mid: bt.Row("KXBTC15M", "T", 10_000, 600, 100.5, 101.0, 40, 1, mid)
        on, off = bt.Params(blend_reversion=-0.5, learn_basis=False), bt.Params(blend_reversion=0.0, learn_basis=False)
        self.assertEqual(bt.predict(mk(None), bars, on), bt.predict(mk(None), bars, off))
        self.assertLess(bt.predict(mk(0.6), bars, on), bt.predict(mk(0.6), bars, off))

    def test_default_off(self):
        self.assertEqual(Config().blend_reversion, 0.0)


class ZFeatureTest(unittest.TestCase):
    def test_fit_blend_z_recovers_weights(self):
        import random

        rnd = random.Random(1)
        rows, raw, zs = [], [], []
        for _ in range(4000):
            p = rnd.uniform(0.05, 0.95)
            mid = rnd.uniform(0.05, 0.95)   # independent of p, so the weights are identifiable
            z = rnd.gauss(0, 1)
            q = 1 / (1 + math.exp(-(0.4 * bt._lg(p, 1e-4) + 0.7 * bt._lg(mid, 0.01) - 0.2 * z)))
            rows.append(bt.Row("KXBTC15M", "t", 0, 300, 1.0, 1.0, 0, int(rnd.random() < q), mid))
            raw.append(p)
            zs.append(z)
        a, b, c = bt.fit_blend_z(rows, raw, zs)
        self.assertAlmostEqual(a, 0.4, delta=0.08)
        self.assertAlmostEqual(b, 0.7, delta=0.08)
        self.assertAlmostEqual(c, -0.2, delta=0.08)
