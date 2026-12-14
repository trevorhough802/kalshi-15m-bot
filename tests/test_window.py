import unittest
from unittest import mock

from kalshi_bot import webapp


class FakeProc:
    def __init__(self, ended_after=None):
        self.ended_after = ended_after

    def poll(self):
        return None if self.ended_after is None else 0


class FakeApp:
    def __init__(self):
        self.bye_at = 0.0
        self.last_seen = 0.0
        self.seen_once = False


class WindowGone(unittest.TestCase):
    def check(self, now, app, proc, started=1000.0):
        with mock.patch.object(webapp.time, "time", return_value=now):
            return webapp.window_gone(app, proc, started)

    def test_normal_window_open_then_closed(self):
        app = FakeApp(); app.seen_once = True; app.last_seen = 1059
        self.assertFalse(self.check(1060, app, FakeProc()))
        p = FakeProc(ended_after=1); p._ended_at = 1065       # user closed it after a minute
        self.assertTrue(self.check(1066, app, p))

    def test_edge_handoff_keeps_app_alive(self):
        # the Edge we started exits at once because another Edge with the profile takes the window
        app = FakeApp()
        p = FakeProc(ended_after=0); p._ended_at = 1000.5
        self.assertFalse(self.check(1003, app, p))           # page hasn't connected yet
        app.seen_once = True; app.last_seen = 1100
        self.assertFalse(self.check(1200, app, p))           # page is polling
        self.assertFalse(self.check(1240, app, p))           # minimized: slow polling is fine
        self.assertTrue(self.check(1260, app, p))            # silent > 150s: window closed

    def test_never_connected(self):
        app = FakeApp()
        p = FakeProc(ended_after=0); p._ended_at = 1000.2
        self.assertFalse(self.check(1080, app, p))
        self.assertTrue(self.check(1095, app, p))

    def test_close_signal_and_reload(self):
        app = FakeApp(); app.seen_once = True
        p = FakeProc(ended_after=0); p._ended_at = 1000.2   # handed-off window
        app.bye_at = 1500; app.last_seen = 1499
        self.assertFalse(self.check(1502, app, p))           # wait: could be a reload
        app.last_seen = 1501                                 # it was a reload: polled again
        self.assertFalse(self.check(1510, app, p))
        app.bye_at = 1600
        self.assertTrue(self.check(1605, app, p))            # closed for real

    def test_plain_browser_tab(self):
        app = FakeApp(); app.seen_once = True; app.last_seen = 1000
        self.assertFalse(self.check(1100, app, None))
        self.assertTrue(self.check(1151, app, None))


if __name__ == "__main__":
    unittest.main()
