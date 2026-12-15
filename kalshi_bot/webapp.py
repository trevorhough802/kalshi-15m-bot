"""Desktop app shell: a local HTTP API + HTML interface shown in a chromeless Edge app window.

Security: the server listens on 127.0.0.1 only, checks the Host header (DNS rebinding) and
requires a random per-launch token on every request, so other web pages on this machine
cannot drive the bot.

Lifecycle: closing the app window stops the bot and exits.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import requests
from cryptography.hazmat.primitives import serialization

from . import __version__, clock
from . import settings as S
from .datadir import data_dir, migrate
from .updater import CHECK_EVERY_S, Updater, cleanup_old
from .bot import Bot, friendly_kalshi_error
from .client import KalshiClient
from .config import Config
from .learner import GROUPS, LEDGER_GROUP, Learner, prior_for
from .ledger import Ledger

DB_PATH = "bot.db"
KEY_FILE = "kalshi_private_key.pem"
LEDGER_MODE = {"practice": "paper", "demo": "demo", "real": "live"}
VERDICT_TARGET = 100      # rounds for a firm answer
VERDICT_MIN = 30          # rounds before any verdict

log = logging.getLogger("app")


def resource(name: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    if getattr(sys, "_MEIPASS", None):
        return os.path.join(base, "kalshi_bot", "web", name)
    return os.path.join(base, "web", name)


# --------------------------------------------------------------------- logging
class LogBuffer(logging.Handler):
    def __init__(self, maxlen: int = 3000):
        super().__init__()
        self.items: collections.deque = collections.deque(maxlen=maxlen)
        self.next_id = 1
        self.lock_ = threading.Lock()

    def emit(self, record):
        with self.lock_:
            self.items.append({"id": self.next_id, "ts": record.created,
                               "level": record.levelname, "msg": record.getMessage()})
            self.next_id += 1

    def since(self, last_id: int) -> list[dict]:
        with self.lock_:
            return [i for i in self.items if i["id"] > last_id][-500:]


# ----------------------------------------------------------------------- bot
class BotRunner:
    """Owns the bot thread. The Bot (and its SQLite connection) is created inside that thread."""

    def __init__(self):
        self.bot: Bot | None = None
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.stopping = False

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, cfg) -> None:
        self.error, self.bot, self.stopping = None, None, False

        def target():
            try:
                self.bot = Bot(cfg)
                self.bot.run()
            except SystemExit as e:
                self.error = str(e.code)
            except Exception as e:  # reported to the window
                self.error = f"{type(e).__name__}: {e}"
                logging.getLogger("bot").exception("bot crashed")

        self.thread = threading.Thread(target=target, daemon=True, name="bot")
        self.thread.start()

    def stop(self, wait: float = 0.0) -> None:
        self.stopping = True
        if self.bot is not None:
            self.bot.request_stop()
        if wait and self.thread is not None:
            self.thread.join(wait)


# ----------------------------------------------------------------------- app
class AppState:
    def __init__(self):
        self.settings = S.load()
        self.runner = BotRunner()
        self.logbuf = LogBuffer()
        self.last_seen = time.time()
        self.seen_once = False
        self.bye_at = 0.0
        self.quit = threading.Event()
        self.run_mode: str | None = None
        self.lock = threading.Lock()
        root = logging.getLogger()
        root.handlers = [self.logbuf]
        root.setLevel(logging.WARNING)
        fh = logging.FileHandler("app.log", encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(fh)
        self.updater = Updater()
        self.restart = threading.Event()       # set after an update is installed
        self.restart_exe: str | None = None
        self.started = time.time()
        self._bal_cache: dict[str, tuple[float, float | None]] = {}
        self._bal_pending: set[str] = set()
        self.learners: dict[str, Learner] = {}
        self._acc_cache: dict[tuple, tuple] = {}
        self._stopped_settle_next: dict[str, float] = {}
        self._stopped_settle_tries: dict[str, int] = {}

    # --------------------------------------------------------------- updates
    def page_closed(self) -> dict:
        """The window's page is unloading (closed, or reloading: a reload polls again at once)."""
        self.bye_at = time.time()
        return {"ok": True}

    def request_quit(self) -> dict:
        """Another copy of the app (a newer version) is taking over. Never while betting."""
        if self.runner.running:
            return {"ok": False, "error": "The bot is running in the open window."}
        self.quit.set()
        return {"ok": True}

    def settle_loop(self) -> None:
        while True:
            time.sleep(10)
            try:
                self.settle_while_stopped()
            except Exception as e:
                log.debug("scoring while stopped failed: %s", e)
            try:
                self.learn_while_stopped()
            except Exception as e:
                log.debug("self-learning while stopped failed: %s", e)

    def learn_while_stopped(self) -> None:
        """Keep learning from finished rounds while the bot is stopped (the bot does it while running)."""
        if not self.learners:
            prior = prior_for(Config())        # same defaults the bot runs with
            self.learners = {g: Learner(DB_PATH, g, prior) for g in GROUPS}
        if self.runner.running:
            return
        for lr in self.learners.values():
            lr.update(20.0)

    def learning(self, lmode: str, bot) -> dict | None:
        lr = bot.learner if bot is not None else self.learners.get(LEDGER_GROUP.get(lmode, "pooled"))
        if lr is None:
            return None
        return {**lr.status, "enabled": bool(self.settings.get("self_learn", True))}

    def update_loop(self) -> None:
        """Check at launch and every 6 hours. Installs by itself only right after launch,
        while the bot isn't running; later it downloads and waits for 'Restart to update'."""
        up = self.updater
        cleanup_old()
        time.sleep(2)
        while True:
            auto = self.settings.get("auto_update", True)
            if up.exe:
                up.check()
                if auto and up.status == "available":
                    up.download()
                if (auto and up.status == "ready" and not self.runner.running
                        and time.time() - self.started < 120):
                    try:
                        self._install_and_restart()
                        return
                    except Exception as e:  # keep running the current version
                        log.error("update install failed: %s", e)
            time.sleep(CHECK_EVERY_S)

    def _install_and_restart(self) -> None:
        self.restart_exe = self.updater.install()
        self.restart.set()

    def check_update(self) -> dict:
        v = self.updater.check()
        return {"ok": v["status"] != "error", "update": v}

    def install_update(self) -> dict:
        up = self.updater
        if self.runner.running:
            return {"ok": False, "error": "Stop the bot first, then install the update."}
        if up.exe is None:
            return {"ok": False, "error": "Updates install only in the KalshiBot.exe app."}
        if up.status not in ("ready", "available"):
            up.check()
        if up.status == "available" and not up.download():
            return {"ok": False, "error": up.message}
        if up.status != "ready":
            return {"ok": False, "error": up.message or "No update to install."}
        self._install_and_restart()
        return {"ok": True}

    # ---------------------------------------------------------------- state
    def public_settings(self) -> dict:
        s = dict(self.settings)
        s["has_key"] = S.has_key(s)
        s["key_file_name"] = os.path.basename(s["key_path"]) if s.get("key_path") else ""
        s["presets"] = S.PRESETS
        s["advanced"] = [{"name": n, "label": lb, "help": h, "unit": u} for n, lb, h, u in S.ADVANCED]
        s["coin_names"] = {k: {"name": v[0], "sym": v[1]} for k, v in S.COIN_NAMES.items()}
        s["app_dir"] = os.getcwd()
        return s

    def state(self, since: int) -> dict:
        self.last_seen = time.time()
        self.seen_once = True
        r = self.runner
        running = r.running
        bot = r.bot if running else None
        mode = self.run_mode if running and self.run_mode else self.settings["mode"]
        lmode = LEDGER_MODE[mode]
        led = Ledger(DB_PATH)
        try:
            sm = led.summary(lmode)
            cards = []
            for series, (name, sym) in S.COIN_NAMES.items():
                c = {"series": series, "name": name, "sym": sym,
                     "enabled": series in self.settings["coins"]}
                if bot is not None and series in bot.states:
                    v = dict(bot.states[series].view)
                    c.update({k: v.get(k) for k in ("ticker", "open_ts", "close_ts", "spot", "strike",
                                                     "p", "bid", "ask", "reason", "kind", "hold")})
                    if v.get("ticker"):
                        n, up, cost = led.position(v["ticker"], lmode)
                        c["pos"] = {"n": n, "up": up, "cost": cost} if n else None
                    c["live"] = True
                else:
                    c["live"] = False
                cards.append(c)
            cal = self.accuracy(led, lmode)
        finally:
            led.db.close()
        if mode == "practice":
            balance = self.settings["paper_bankroll"] + sm["pnl"] - sm["open_cost"]
        else:
            balance = getattr(bot, "_balance", None) if bot else None
            if balance is None:
                balance = self.kalshi_balance(mode)
        err, r.error = (r.error, None) if not running else (None, r.error)
        return {
            "now": clock.now(), "running": running, "stopping": running and r.stopping,
            "mode": mode, "error": err,
            "feed": (None if bot is None else "index" if bot.use_kalshi_ws else "coinbase"),
            "summary": {**sm, "balance": balance},
            "cards": cards,
            "verdict": {**cal, "target": VERDICT_TARGET, "min": VERDICT_MIN},
            "learning": self.learning(lmode, bot),
            "log": self.logbuf.since(since),
            "detail_log": logging.getLogger().level <= logging.INFO,
            "update": self.updater.view(),
            "restarting": self.restart.is_set(),
        }

    # Practice and Real Money run the same model on the same Kalshi markets, so their accuracy
    # samples are pooled. Demo trades on Kalshi's test exchange, whose prices are not real.
    ACCURACY_MODES = {"paper": ("paper", "live"), "live": ("paper", "live"), "demo": ("demo",)}

    def accuracy(self, led: Ledger, lmode: str) -> dict:
        modes = self.ACCURACY_MODES.get(lmode, (lmode,))
        key = (modes, led.scored_version(modes))
        if self._acc_cache.get(modes, (None,))[0] != key:     # recompute only when a round is scored
            self._acc_cache[modes] = (key, led.calibration(modes))
        cal = self._acc_cache[modes][1]
        return {**cal, "pooled": len(modes) > 1}

    def settle_while_stopped(self) -> None:
        """Score finished rounds even when the bot isn't running (public market data, no key)."""
        if self.runner.running:
            return
        led = Ledger(DB_PATH)
        try:
            now = clock.now()
            pending = [t for t in led.unsettled_tickers(now, grace_s=5)
                       if self._stopped_settle_next.get(t, 0) <= now][:20]
            if not pending:
                return
            clients = {}
            for ticker in pending:
                tries = self._stopped_settle_tries.get(ticker, 0) + 1
                self._stopped_settle_tries[ticker] = tries
                self._stopped_settle_next[ticker] = now + min(600.0, 15.0 * tries)
                row = led.db.execute("SELECT mode FROM snapshots WHERE ticker=? LIMIT 1", (ticker,)).fetchone()
                env = "demo" if row and row["mode"] == "demo" else "prod"
                try:
                    m = clients.setdefault(env, KalshiClient(env)).market(ticker)
                except Exception:
                    continue
                result = (m.get("result") or "").lower()
                if result in ("yes", "no"):
                    led.settle_snapshots(ticker, result)
        finally:
            led.db.close()

    def kalshi_balance(self, mode: str) -> float | None:
        """Kalshi cash for Demo/Real while the bot is stopped: cached, refreshed in the background."""
        s = self.settings
        env = "demo" if mode == "demo" else "prod"
        if not S.has_key(s) or s.get("key_env", "prod") != env:
            return None
        ts, val = self._bal_cache.get(mode, (0.0, None))
        if time.time() - ts > 30 and mode not in self._bal_pending:
            self._bal_pending.add(mode)

            def fetch():
                try:
                    v = KalshiClient(env, s["key_id"], s["key_path"]).balance_dollars()
                except Exception:
                    v = self._bal_cache.get(mode, (0.0, None))[1]
                self._bal_cache[mode] = (time.time(), v)
                self._bal_pending.discard(mode)
            threading.Thread(target=fetch, daemon=True).start()
        return val

    def history(self, q: dict) -> dict:
        def one(k, default=None):
            v = q.get(k, [default])[0]
            return v if v not in ("", None) else default
        mode = one("mode", "practice")
        led = Ledger(DB_PATH)
        try:
            return led.query_trades(
                mode=None if mode == "all" else LEDGER_MODE.get(mode, "paper"),
                start=float(one("start")) if one("start") else None,
                end=float(one("end")) if one("end") else None,
                series=[x for x in (one("series", "") or "").split(",") if x] or None,
                side=one("side"), result=one("result"), search=one("search", "") or "",
                limit=min(int(one("limit", 200)), 100000), offset=int(one("offset", 0)))
        finally:
            led.db.close()

    def history_csv(self, q: dict) -> bytes:
        import csv
        import io
        from datetime import datetime
        data = self.history({**q, "limit": ["100000"], "offset": ["0"]})
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["time", "mode", "coin", "market", "bet", "contracts", "price", "fee", "cost",
                     "sold_early", "sale_proceeds", "status", "result", "profit", "model_win_prob",
                     "edge", "seconds_left_at_entry", "order_id"])
        names = {"paper": "practice", "demo": "demo", "live": "real"}
        for r in data["rows"]:
            w.writerow([datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S"),
                        names.get(r["mode"], r["mode"]), S.COIN_NAMES.get(r["series"], (r["series"], ""))[1],
                        r["ticker"], "UP" if r["buy_yes"] else "DOWN", r["count"], f'{r["price"]:.4f}',
                        f'{r["fee"]:.2f}', f'{r["count"] * r["price"] + r["fee"]:.2f}', r.get("closed") or 0,
                        f'{r.get("exit_proceeds") or 0:.2f}', r["status"], r["result"] or "",
                        "" if r["pnl"] is None else f'{r["pnl"]:.2f}', f'{r["p_model"]:.4f}',
                        f'{r["edge"]:.4f}', f'{r["tau"]:.0f}', r["order_id"]])
        return out.getvalue().encode("utf-8-sig")

    def bets(self, mode: str) -> list[dict]:
        led = Ledger(DB_PATH)
        try:
            rows = led.recent_trades(LEDGER_MODE.get(mode, "paper"), 500)
            return [dict(r) for r in rows]
        finally:
            led.db.close()

    # --------------------------------------------------------------- actions
    def set_mode(self, mode: str) -> dict:
        if self.runner.running:
            return {"ok": False, "error": "Stop the bot before switching modes."}
        if mode not in LEDGER_MODE:
            return {"ok": False, "error": "Unknown mode."}
        self.settings["mode"] = mode
        S.save(self.settings)
        return {"ok": True}

    def start(self, body: dict) -> dict:
        with self.lock:
            if self.runner.running:
                return {"ok": False, "error": "The bot is already running."}
            try:
                cfg = S.to_config(self.settings)
            except ValueError as e:
                return {"ok": False, "error": str(e), "goto": "settings"}
            cfg.db_path = DB_PATH
            if self.settings["mode"] == "real" and body.get("confirm") != "YES":
                return {"ok": False, "error": "Type YES to confirm real-money trading."}
            if os.path.exists(cfg.kill_switch_file):
                if body.get("remove_stop"):
                    os.remove(cfg.kill_switch_file)
                else:
                    return {"ok": False, "stop_file": True,
                            "error": "A STOP file in the app folder is blocking new bets."}
            self.run_mode = self.settings["mode"]
            self.runner.start(cfg)
            return {"ok": True}

    def stop(self) -> dict:
        self.runner.stop()
        return {"ok": True}

    def save_settings(self, form: dict) -> dict:
        s = dict(self.settings)
        errors = []
        for k in ("key_id", "key_env", "preset"):
            if k in form:
                s[k] = str(form[k]).strip()
        if "coins" in form:
            s["coins"] = [c for c in form["coins"] if c in S.COIN_NAMES]
        numeric = ["max_cost_per_market", "max_cost_per_window", "daily_loss_limit", "paper_bankroll",
                   "kelly_fraction"] + [n for n, *_ in S.ADVANCED]
        for k in numeric:
            if k in form:
                try:
                    s[k] = float(form[k])
                except (TypeError, ValueError):
                    errors.append(f"'{form[k]}' is not a number.")
        if "auto_update" in form:
            s["auto_update"] = bool(form["auto_update"])
        if "early_exit" in form:
            s["early_exit"] = bool(form["early_exit"])
        if "self_learn" in form:
            s["self_learn"] = bool(form["self_learn"])
        if "quiet_times_et" in form:
            times = [t.strip() for t in str(form["quiet_times_et"]).split(",") if t.strip()]
            ok = all(len(t.split(":")) == 2 and all(x.isdigit() for x in t.split(":"))
                     and 0 <= int(t.split(":")[0]) < 24 and 0 <= int(t.split(":")[1]) < 60 for t in times)
            if ok:
                s["quiet_times_et"] = ", ".join(times)
            else:
                errors.append("News pause times must look like 08:30, 14:00.")
        if not s["coins"]:
            errors.append("Choose at least one coin.")
        if any(s[k] <= 0 for k in ("max_cost_per_market", "max_cost_per_window",
                                   "daily_loss_limit", "paper_bankroll")):
            errors.append("Money limits must be more than $0.")
        if not 0 < s["kelly_fraction"] <= 1:
            errors.append("Bet sizing must be between 0 and 1.")
        if not 0 < s["min_price"] < s["max_price"] < 1:
            errors.append("Lowest/highest price must be between 0 and 1, lowest first.")
        if errors:
            return {"ok": False, "error": " ".join(dict.fromkeys(errors))}
        self.settings = s
        S.save(s)
        return {"ok": True, "settings": self.public_settings()}

    def import_key(self, body: dict) -> dict:
        content = body.get("content", "")
        try:
            serialization.load_pem_private_key(content.encode(), password=None)
        except Exception:
            return {"ok": False, "error": "That file isn't a valid private key (.pem/.key). Use the "
                                          "file Kalshi gave you when you created the API key."}
        path = os.path.abspath(KEY_FILE)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        self.settings["key_path"] = path
        S.save(self.settings)
        return {"ok": True, "settings": self.public_settings()}

    def remove_key(self) -> dict:
        self.settings.update({"key_path": "", "key_id": ""})
        S.save(self.settings)
        return {"ok": True, "settings": self.public_settings()}

    def test_connection(self, body: dict) -> dict:
        key_id = str(body.get("key_id") or self.settings["key_id"]).strip()
        env = body.get("key_env") or self.settings["key_env"]
        path = self.settings["key_path"]
        if not key_id or not path:
            return {"ok": False, "error": "Enter your API key ID and import your key file first."}
        try:
            client = KalshiClient(env, key_id, path)
            client.sync_clock()
            bal = client.balance_dollars()
            off = clock.offset
            note = (f" Note: this PC's clock is {abs(off):.0f}s off; the bot corrects for it, but "
                    "turning on 'Set time automatically' in Windows is recommended.") if abs(off) > 2 else ""
            return {"ok": True, "message": f"Connected. Balance ${bal:,.2f}.{note}"}
        except Exception as e:
            text = str(e)
            if "403" in text:
                return {"ok": True, "message": "Connected (read-only key: fine for Practice)."}
            if "Connection" in type(e).__name__ or "Timeout" in type(e).__name__:
                return {"ok": False, "error": "Couldn't reach Kalshi. Check your internet connection."}
            return {"ok": False, "error": friendly_kalshi_error(e)[:260]}

    def set_detail_log(self, on: bool) -> dict:
        logging.getLogger().setLevel(logging.INFO if on else logging.WARNING)
        return {"ok": True}

    def finish_onboarding(self) -> dict:
        self.settings["first_run"] = False
        S.save(self.settings)
        return {"ok": True}


# -------------------------------------------------------------------- server
def make_handler(app: AppState, token: str, port_ref: list):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep quiet
            pass

        def _allowed(self) -> bool:
            host = self.headers.get("Host", "")
            if host not in (f"127.0.0.1:{port_ref[0]}", f"localhost:{port_ref[0]}"):
                return False
            q = parse_qs(urlparse(self.path).query)
            return self.headers.get("X-Token") == token or q.get("t", [""])[0] == token

        def _json(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self._allowed():
                return self._json({"error": "forbidden"}, 403)
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                with open(resource("index.html"), encoding="utf-8") as fh:
                    html = fh.read().replace("__TOKEN__", token)
                data = html.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif u.path == "/api/ping":
                self._json({"ok": True, "version": __version__, "running": app.runner.running,
                            "pid": os.getpid()})
            elif u.path == "/api/state":
                self._json(app.state(int(q.get("since", ["0"])[0] or 0)))
            elif u.path == "/api/settings":
                self._json(app.public_settings())
            elif u.path == "/api/bets":
                self._json(app.bets(q.get("mode", ["practice"])[0]))
            elif u.path == "/api/history":
                self._json(app.history(q))
            elif u.path == "/api/history.csv":
                data = app.history_csv(q)
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="kalshi-bot-trades-{time.strftime("%Y-%m-%d")}.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._allowed():
                return self._json({"error": "forbidden"}, 403)
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"ok": False, "error": "bad request"}, 400)
            routes = {
                "/api/start": lambda: app.start(body),
                "/api/stop": app.stop,
                "/api/mode": lambda: app.set_mode(body.get("mode", "")),
                "/api/settings": lambda: app.save_settings(body),
                "/api/import-key": lambda: app.import_key(body),
                "/api/remove-key": app.remove_key,
                "/api/test-connection": lambda: app.test_connection(body),
                "/api/detail-log": lambda: app.set_detail_log(bool(body.get("on"))),
                "/api/onboarded": app.finish_onboarding,
                "/api/update/check": app.check_update,
                "/api/update/install": app.install_update,
                "/api/bye": app.page_closed,
                "/api/quit": app.request_quit,
                "/api/open-folder": lambda: (os.startfile(os.getcwd()) if os.name == "nt" else None,
                                             {"ok": True})[1],
            }
            fn = routes.get(urlparse(self.path).path)
            if fn is None:
                return self._json({"error": "not found"}, 404)
            try:
                self._json(fn())
            except Exception as e:
                log.exception("api error")
                self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    return Handler


def find_browser() -> str | None:
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return shutil.which("msedge") or shutil.which("chrome")


def serve(open_window: bool = True, port: int = 0) -> tuple[ThreadingHTTPServer, AppState, str]:
    app = AppState()
    token = secrets.token_urlsafe(24)
    port_ref = [0]
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, token, port_ref))
    port_ref[0] = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True, name="http").start()
    threading.Thread(target=app.settle_loop, daemon=True, name="scoring").start()
    url = f"http://127.0.0.1:{port_ref[0]}/?t={token}"
    return httpd, app, url


INSTANCE_FILE = "instance.json"


def other_instance() -> dict | None:
    """A copy of the app that is already running for this Windows user, if any."""
    try:
        with open(INSTANCE_FILE, encoding="utf-8") as f:
            info = json.load(f)
        r = requests.get(f"http://127.0.0.1:{int(info['port'])}/api/ping",
                         headers={"X-Token": info["token"]}, timeout=1.5)
        if r.ok and r.json().get("ok"):
            return {**info, **r.json()}
    except Exception:
        pass
    return None


def open_window(url: str):
    """Open the app window. Returns the browser process (or None for a normal browser tab)."""
    browser = find_browser()
    if not browser:
        webbrowser.open(url)
        return None
    profile = os.path.join(os.environ.get("LOCALAPPDATA", os.getcwd()), "KalshiBot", "ui-profile")
    os.makedirs(profile, exist_ok=True)
    return subprocess.Popen([browser, f"--app={url}", f"--user-data-dir={profile}",
                             "--window-size=1320,900", "--no-first-run",
                             "--no-default-browser-check", "--disable-features=Translate"])


def window_gone(app: "AppState", proc, started: float) -> bool:
    """Has the user closed the app window?

    Edge hands a new window to an Edge already running with the same profile (an older
    copy's window, or one still closing after an update), and the process we started exits
    at once. So our browser process ending only counts if it ran for a while; otherwise the
    page's own polling decides. Hidden windows poll slowly (Edge throttles timers to about
    once a minute), so silence only counts after 150 seconds.
    """
    now = time.time()
    if app.bye_at and now - app.bye_at > 4 and app.last_seen < app.bye_at:
        return True                                  # page closed and didn't come back (not a reload)
    if proc is not None:
        if proc.poll() is None:
            return False
        ended = getattr(proc, "_ended_at", now)
        if ended - started > 8:
            return True                              # our own window was closed
    if not app.seen_once:
        return now - started > 90                    # the window never connected
    return now - app.last_seen > 150


def main() -> None:
    copied = []
    if getattr(sys, "frozen", False):
        home = data_dir()            # settings, key and bets survive moves and updates
        copied = migrate(home)
        os.chdir(home)
    other = other_instance()
    if other:
        same = other.get("version") == __version__
        if same or other.get("running"):
            # already open (or betting): bring up its window instead of starting a second copy
            open_window(f"http://127.0.0.1:{other['port']}/?t={other['token']}")
            return
        try:                                          # an older copy that is idle: take over
            requests.post(f"http://127.0.0.1:{other['port']}/api/quit",
                          headers={"X-Token": other["token"]}, json={}, timeout=2)
            for _ in range(40):
                if not other_instance():
                    break
                time.sleep(0.25)
        except Exception:
            pass
    httpd, app, url = serve()
    try:
        port = urlparse(url).port
        token = parse_qs(urlparse(url).query)["t"][0]
        with open(INSTANCE_FILE, "w", encoding="utf-8") as f:
            json.dump({"port": port, "token": token, "pid": os.getpid(), "version": __version__}, f)
    except OSError:
        pass
    if copied:
        logging.getLogger("bot").warning("Moved your %s from an older version to %s.",
                                         ", ".join(copied), os.getcwd())
    threading.Thread(target=app.update_loop, daemon=True, name="updater").start()
    started = time.time()
    proc = open_window(url)
    try:
        while not app.restart.is_set() and not app.quit.is_set():
            if proc is not None and proc.poll() is not None and getattr(proc, "_ended_at", None) is None:
                proc._ended_at = time.time()
            if window_gone(app, proc, started):
                break
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        if app.runner.running:
            app.runner.stop(wait=8)
        if app.restart.is_set():
            time.sleep(1.5)                            # let the window show "Restarting..."
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if app.quit.is_set() and proc is not None and proc.poll() is None:
            proc.terminate()
        httpd.shutdown()
        try:
            with open(INSTANCE_FILE, encoding="utf-8") as f:
                if json.load(f).get("pid") == os.getpid():
                    os.remove(INSTANCE_FILE)
        except (OSError, ValueError):
            pass
        if app.restart.is_set() and app.restart_exe:
            # a fresh copy of the new version (not this process's unpacked files)
            env = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
            flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0   # DETACHED_PROCESS | NEW_PROCESS_GROUP
            subprocess.Popen([app.restart_exe], cwd=os.path.dirname(app.restart_exe), env=env,
                             creationflags=flags, close_fds=True)


if __name__ == "__main__":
    main()
