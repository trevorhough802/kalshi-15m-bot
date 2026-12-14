"""Drive the app's local server the way the window does, so a broken route fails the build."""
import os
import shutil
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse

import requests

from kalshi_bot import webapp


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        cls.tmp = tempfile.mkdtemp()
        os.chdir(cls.tmp)
        cls.httpd, cls.app, url = webapp.serve(port=0)
        u = urlparse(url)
        cls.base = f"http://127.0.0.1:{u.port}"
        cls.h = {"X-Token": parse_qs(u.query)["t"][0]}

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        os.chdir(cls.old_cwd)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def get(self, path):
        r = requests.get(self.base + path, headers=self.h, timeout=5)
        self.assertEqual(r.status_code, 200, path)
        return r.json()

    def post(self, path, body=None):
        r = requests.post(self.base + path, headers=self.h, json=body or {}, timeout=5)
        self.assertEqual(r.status_code, 200, path)
        return r.json()

    def test_switch_modes(self):
        for mode in ("real", "demo", "practice"):
            self.assertTrue(self.post("/api/mode", {"mode": mode})["ok"], mode)
            self.assertEqual(self.get("/api/state")["mode"], mode)

    def test_every_route_answers(self):
        for path in ("/api/state", "/api/settings", "/api/bets?mode=practice", "/api/history?mode=all",
                     "/api/ping"):
            self.get(path)
        for path, body in (("/api/settings", {}), ("/api/detail-log", {"on": False}), ("/api/onboarded", {}),
                           ("/api/update/check", {}), ("/api/bye", {}), ("/api/stop", {})):
            self.post(path, body)
        self.app.bye_at = 0
        # every route the server knows must point at a real function
        for name in ("page_closed", "request_quit", "set_mode", "save_settings", "import_key", "remove_key",
                     "test_connection", "set_detail_log", "finish_onboarding", "check_update",
                     "install_update", "start", "stop"):
            self.assertTrue(callable(getattr(self.app, name, None)), name)

    def test_quit_request(self):
        self.assertTrue(self.post("/api/quit")["ok"])
        self.assertTrue(self.app.quit.is_set())
        self.app.quit.clear()

    def test_rejects_without_token(self):
        r = requests.get(self.base + "/api/state", timeout=5)
        self.assertEqual(r.status_code, 403)


if __name__ == "__main__":
    unittest.main()
