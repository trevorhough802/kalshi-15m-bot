import base64
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import padding, rsa  # noqa: E402

from kalshi_bot.client import KalshiClient  # noqa: E402
from kalshi_bot.config import Config  # noqa: E402
from kalshi_bot.ledger import Ledger  # noqa: E402
from kalshi_bot.model import prob_yes, taker_fee  # noqa: E402
from kalshi_bot.strategy import Quote, evaluate  # noqa: E402

SIG = 0.5 / (365 * 86400) ** 0.5  # 50% annualized, per second


class ModelTests(unittest.TestCase):
    def test_at_the_money_is_half(self):
        self.assertAlmostEqual(prob_yes(100_000, 100_000, 600, SIG), 0.5, places=6)

    def test_monotone_in_spot(self):
        lo = prob_yes(99_900, 100_000, 600, SIG)
        hi = prob_yes(100_100, 100_000, 600, SIG)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_more_time_means_less_certainty(self):
        near = prob_yes(100_100, 100_000, 120, SIG)
        far = prob_yes(100_100, 100_000, 800, SIG)
        self.assertGreater(near, far)

    def test_settlement_minute_uses_realized_average(self):
        # 10s left, the first 50s averaged well above strike: near-certain YES
        p = prob_yes(100_000, 100_000, 10, SIG, realized_avg=100_200)
        self.assertGreater(p, 0.99)

    def test_fee(self):
        self.assertEqual(taker_fee(0.50, 100), 1.75)
        self.assertEqual(taker_fee(0.50, 1), 0.02)


class StrategyTests(unittest.TestCase):
    def q(self, bid, ask):
        return Quote("T", 0, 900, 100.0, bid, ask, 500, 500)

    def test_buys_yes_when_underpriced(self):
        sig, _ = evaluate(self.q(0.48, 0.50), 0.60, Config())
        self.assertTrue(sig.buy_yes)
        self.assertAlmostEqual(sig.price, 0.50)

    def test_buys_no_when_overpriced(self):
        sig, _ = evaluate(self.q(0.60, 0.62), 0.45, Config())
        self.assertFalse(sig.buy_yes)
        self.assertAlmostEqual(sig.price, 0.40)      # NO ask = 1 - YES bid
        self.assertAlmostEqual(sig.yes_price, 0.60)  # order is an ask at the YES bid

    def test_no_trade_without_edge(self):
        sig, why = evaluate(self.q(0.49, 0.51), 0.52, Config())
        self.assertIsNone(sig)


class LedgerTests(unittest.TestCase):
    def test_settle_pnl(self):
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(os.path.join(d, "t.db"))
            led.record_trade(ts=1, mode="paper", series="S", ticker="T", close_ts=10, buy_yes=1,
                             count=10, price=0.40, fee=0.17, p_model=0.5, edge=0.05, tau=100,
                             order_id="p")
            led.settle("T", "yes")
            self.assertAlmostEqual(led.total_realized("paper"), 10 - 4.0 - 0.17)
            led.db.close()


class SigningTests(unittest.TestCase):
    def test_rsa_pss_signature_verifies(self):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "k.pem")
            with open(p, "wb") as fh:
                fh.write(key.private_bytes(serialization.Encoding.PEM,
                                           serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
            c = KalshiClient("prod", "kid", p)
        h = c._headers("post", c.base + "/portfolio/events/orders?x=1")
        msg = (h["KALSHI-ACCESS-TIMESTAMP"] + "POST" + "/trade-api/v2/portfolio/events/orders").encode()
        key.public_key().verify(
            base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), msg,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256())


if __name__ == "__main__":
    unittest.main()
