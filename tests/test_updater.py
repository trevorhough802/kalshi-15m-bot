import hashlib
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kalshi_bot import __version__, updater
from kalshi_bot.updater import Updater, cleanup_old, is_newer

NEW_EXE = b"MZ new version " * 5000


class FakeGitHub(BaseHTTPRequestHandler):
    tag = "v99.0.0"
    digest = "sha256:" + hashlib.sha256(NEW_EXE).hexdigest()
    seen_auth: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        FakeGitHub.seen_auth.append(self.headers.get("Authorization"))
        if self.headers.get("Authorization") != "Bearer good-token":
            return self.reply(401, b'{"message":"Bad credentials"}')
        if self.path.endswith("/releases/latest"):
            body = {"tag_name": FakeGitHub.tag, "body": "- **Faster** things",
                    "assets": [{"id": 7, "name": "KalshiBot.exe", "size": len(NEW_EXE),
                                "digest": FakeGitHub.digest}]}
            return self.reply(200, json.dumps(body).encode())
        if self.path.endswith("/releases/assets/7"):
            assert self.headers.get("Accept") == "application/octet-stream"
            return self.reply(200, NEW_EXE, "application/octet-stream")
        self.reply(404, b"{}")

    def reply(self, code, data, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class UpdaterTests(unittest.TestCase):
    def setUp(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHub)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.old_api = (updater.API, updater.DEFAULT_API)
        # treat the fake server as "the real GitHub" so sign-in handling is exercised
        updater.API = updater.DEFAULT_API = f"http://127.0.0.1:{self.httpd.server_port}/repos/x/y"
        self.dir = tempfile.mkdtemp()
        self.exe = os.path.join(self.dir, "KalshiBot.exe")
        with open(self.exe, "wb") as f:
            f.write(b"MZ old version")
        FakeGitHub.tag = "v99.0.0"
        FakeGitHub.digest = "sha256:" + hashlib.sha256(NEW_EXE).hexdigest()

    def tearDown(self):
        updater.API, updater.DEFAULT_API = self.old_api
        self.httpd.shutdown()

    def make(self, token="good-token"):
        return Updater(exe_path=self.exe, token_fn=lambda: token)

    def test_versions(self):
        self.assertTrue(is_newer("v1.10.0", "1.9.9"))
        self.assertFalse(is_newer("v1.2.0", "1.2.0"))
        self.assertFalse(is_newer("v1.1.9", "1.2.0"))
        self.assertTrue(__version__.count(".") == 2)

    def test_full_update(self):
        up = self.make()
        self.assertEqual(up.check()["status"], "available")
        self.assertEqual(up.view()["version"], "99.0.0")
        self.assertTrue(up.download())
        self.assertEqual(up.status, "ready")
        path = up.install()
        self.assertEqual(path, self.exe)
        with open(self.exe, "rb") as f:
            self.assertEqual(f.read(), NEW_EXE)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "KalshiBot.old.exe")))
        cleanup_old(self.exe)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "KalshiBot.old.exe")))

    def test_tampered_download_is_rejected(self):
        FakeGitHub.digest = "sha256:" + "0" * 64
        up = self.make()
        up.check()
        self.assertFalse(up.download())
        self.assertEqual(up.status, "error")
        self.assertIn("checksum", up.message)
        self.assertEqual(os.listdir(self.dir), ["KalshiBot.exe"])      # nothing left behind
        with self.assertRaises(RuntimeError):
            up.install()

    def test_up_to_date(self):
        FakeGitHub.tag = "v" + __version__
        self.assertEqual(self.make().check()["status"], "current")

    def test_no_sign_in_on_this_pc(self):
        v = self.make(token=None).check()
        self.assertEqual(v["status"], "error")
        self.assertIn("signed in", v["message"])

    def test_expired_sign_in(self):
        v = self.make(token="expired").check()
        self.assertEqual(v["status"], "error")
        self.assertIn("expired", v["message"])

    def test_running_from_source_never_installs(self):
        up = Updater(exe_path=None, token_fn=lambda: "good-token")
        up.exe = None
        up.check()
        self.assertFalse(up.download())
        self.assertFalse(up.view()["can_install"])

    def test_saved_token_never_prompts(self):
        # whatever this machine has, the call must return quickly without UI
        tok = updater.saved_github_token()
        self.assertTrue(tok is None or isinstance(tok, str))


if __name__ == "__main__":
    unittest.main()
