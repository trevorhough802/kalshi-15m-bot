import os
import tempfile
import unittest

from kalshi_bot.ledger import Ledger

DAY = 86400.0


class History(unittest.TestCase):
    def setUp(self):
        self.led = Ledger(os.path.join(tempfile.mkdtemp(), "bot.db"))
        T = 1_800_000_000.0
        self.T = T
        for ts, mode, series, tk, up, res in [
            (T - 3 * DAY, "paper", "KXBTC15M", "KXBTC15M-A-1900", 1, "yes"),   # won
            (T - 2 * DAY, "live", "KXETH15M", "KXETH15M-B-1915", 0, "yes"),    # lost
            (T - 1 * DAY, "live", "KXBTC15M", "KXBTC15M-C-1930", 1, "no"),     # lost
            (T, "live", "KXSOL15M", "KXSOL15M-D-1945", 1, None),               # open
            (T, "demo", "KXBTC15M", "KXBTC15M-E-2000", 0, None),
        ]:
            self.led.record_trade(ts=ts, mode=mode, series=series, ticker=tk, close_ts=ts + 600, buy_yes=up,
                                  count=10, price=0.5, fee=0.1, p_model=0.6, edge=0.05, tau=300, order_id="x")
            if res:
                self.led.settle(tk, res)

    def q(self, **kw):
        return self.led.query_trades(**kw)

    def test_mode_separation(self):
        self.assertEqual(self.q(mode="live")["totals"]["count"], 3)
        self.assertEqual(self.q(mode="paper")["totals"]["count"], 1)
        self.assertEqual(self.q()["totals"]["count"], 5)          # all modes

    def test_filters(self):
        self.assertEqual(self.q(mode="live", start=self.T - 1.5 * DAY)["totals"]["count"], 2)
        self.assertEqual(self.q(end=self.T - 1.5 * DAY)["totals"]["count"], 2)
        self.assertEqual(self.q(series=["KXBTC15M"])["totals"]["count"], 3)
        self.assertEqual(self.q(series=["KXBTC15M", "KXSOL15M"], mode="live")["totals"]["count"], 2)
        self.assertEqual(self.q(side="down")["totals"]["count"], 2)
        self.assertEqual(self.q(result="open")["totals"]["count"], 2)
        self.assertEqual(self.q(result="lost", mode="live")["totals"]["count"], 2)
        self.assertEqual([r["ticker"] for r in self.q(result="won")["rows"]], ["KXBTC15M-A-1900"])
        self.assertEqual(self.q(search="1915")["rows"][0]["ticker"], "KXETH15M-B-1915")

    def test_totals_and_paging(self):
        t = self.q(mode="live")["totals"]
        self.assertAlmostEqual(t["staked"], 3 * 5.1)
        self.assertEqual((t["finished"], t["wins"]), (2, 0))
        self.assertAlmostEqual(t["pnl"], -10.2)
        page = self.q(limit=2, offset=2)
        self.assertEqual(len(page["rows"]), 2)
        self.assertEqual(page["totals"]["count"], 5)              # totals cover every match

    def test_sold_early_filter(self):
        self.led.record_exit(ts=self.T + 60, mode="live", series="KXSOL15M", ticker="KXSOL15M-D-1945",
                             buy_yes=1, count=10, price=0.8, fee=0.05, p_hold=0.7, p_hold_hi=0.75, tau=200,
                             order_id="s")
        rows = self.q(result="sold")["rows"]
        self.assertEqual([r["ticker"] for r in rows], ["KXSOL15M-D-1945"])
        self.assertEqual(self.q(result="won")["totals"]["count"], 1)  # a sale is not a settlement win

    def test_calibration_per_mode(self):
        for mode, p in (("paper", 0.9), ("live", 0.1), (None, 0.9)):   # None = row from before modes were stored
            self.led.record_snapshot(ts=self.T, mode=mode, series="KXBTC15M", ticker="KXBTC15M-A-1900",
                                     close_ts=self.T, tau=300, spot=1, strike=1, sigma=0.5, p_model=p, yes_bid=0.5, yes_ask=0.5)
        self.led.settle_snapshots("KXBTC15M-A-1900", "yes")
        self.assertEqual(self.led.calibration("paper")["n"], 2)
        self.assertAlmostEqual(self.led.calibration("live")["model"], 0.81)
        self.assertEqual(self.led.calibration("demo")["n"], 0)
        self.assertEqual(self.led.calibration()["n"], 3)


if __name__ == "__main__":
    unittest.main()
