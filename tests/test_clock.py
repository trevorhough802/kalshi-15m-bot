import json
import os
import tempfile
import threading
import time
import unittest
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot import clock
from kalshi_bot.bot import friendly_kalshi_error
from kalshi_bot.client import KalshiClient, KalshiError

SKEW = 39.0   # the fake server's clock is 39 s behind this PC (the PC is fast)


class FakeKalshi(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def server_time(self):
        return time.time() - SKEW

    def date_time_string(self, timestamp=None):   # the Date header send_response adds
        return formatdate(self.server_time(), usegmt=True)

    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.endswith("/exchange/status"):
            return self.send(200, {"exchange_active": True})
        if self.path.endswith("/portfolio/balance"):
            ts = int(self.headers.get("KALSHI-ACCESS-TIMESTAMP", "0")) / 1000
            if abs(ts - self.server_time()) > 5:
                return self.send(401, {"error": {"code": "header_timestamp_expired",
                                                 "message": "header timestamp expired"}})
            return self.send(200, {"balance": 12345})
        self.send(404, {})


class ClockTests(unittest.TestCase):
    def setUp(self):
        clock.offset, clock.synced = 0.0, False
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeKalshi)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        tmp = tempfile.mkdtemp()
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.key_path = os.path.join(tmp, "k.pem")
        with open(self.key_path, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))

    def tearDown(self):
        self.httpd.shutdown()
        clock.offset, clock.synced = 0.0, False

    def client(self):
        c = KalshiClient("prod", "key-id", self.key_path)
        c.base = f"http://127.0.0.1:{self.httpd.server_port}/trade-api/v2"
        return c

    def test_estimate_offset_narrows_with_samples(self):
        # true offset -39.3; server seconds observed at various local times
        true = -39.3
        samples = []
        for t in (1000.00, 1000.17, 1000.34, 1000.51, 1000.68, 1000.85):
            samples.append((t, t + 0.02, int(t + 0.01 + true)))
        off, err = clock.estimate_offset(samples)
        self.assertLess(abs(off - true), 0.25)
        self.assertLess(err, 0.25)

    def test_sync_measures_a_fast_pc_clock(self):
        off = self.client().sync_clock()
        self.assertAlmostEqual(off, -SKEW, delta=0.6)
        self.assertAlmostEqual(clock.now(), time.time() - SKEW, delta=0.6)

    def test_signed_request_recovers_from_expired_timestamp(self):
        c = self.client()
        self.assertFalse(clock.synced)
        self.assertAlmostEqual(c.balance_dollars(), 123.45)   # 401 -> resync -> retry succeeds
        self.assertTrue(clock.synced)

    def test_without_resync_the_request_fails(self):
        c = self.client()
        c.sync_clock = lambda: None                           # pretend syncing is impossible
        with self.assertRaises(KalshiError) as ctx:
            c.balance_dollars()
        self.assertIn("timestamp", str(ctx.exception))
        self.assertIn("clock", friendly_kalshi_error(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
