"""Self-learning correction layer that keeps improving while the app runs.

The physics model (model.py) is never changed. On top of it the learner fits a small
correction from the bot's own settled rounds:

    p_learned = sigmoid(a + b * logit(p_model) + c * logit(market_mid))

b recalibrates the model (over- or under-confident), a removes a lean towards UP or DOWN,
and c blends in what the market knows. Only 3 numbers are learned, so it can't memorise noise.

It is refitted within seconds of every round's result, on recent rounds (older rounds fade
out with a 7-day half-life, so it follows changing markets).

Safety: the bot only USES the learned probability once it has PROVEN better than the raw model
on rounds it had not seen yet. Each finished round is scored first with the correction as it
was before that round's result was known, and only then added to the training data. The
correction is switched on only when, over the latest rounds, it beats the raw model with 95%
confidence (uncertainty clustered by 15-minute window, because the coins move together). If it
stops beating the raw model it switches itself off again.
"""
from __future__ import annotations

import math
import sqlite3
import threading
import time

PRIOR = (0.0, 1.0, 0.0)          # a, b, c: "no correction"
BOUNDS = ((-1.0, 1.0), (0.2, 2.0), (0.0, 1.5))
RIDGE = 10.0                     # pull towards no correction, in rounds' worth of evidence
POINTS_PER_ROUND = 8             # estimates sampled per round for training
MAX_POINTS = 32000               # ~4,000 recent rounds
HALF_LIFE_S = 7 * 86400.0
MIN_ROUNDS = 50                  # out-of-sample rounds before the correction may switch on
EVIDENCE_ROUNDS = 400            # judge on the latest rounds, so it can switch itself off again
BACKLOG_REFIT_EVERY = 20         # when catching up on history: refit every N windows

GROUPS = {"pooled": ("paper", "live"), "demo": ("demo",)}
LEDGER_GROUP = {"paper": "pooled", "live": "pooled", "demo": "demo"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS learner_state (
    grp TEXT PRIMARY KEY, a REAL, b REAL, c REAL, rounds INTEGER, updated REAL
);
CREATE TABLE IF NOT EXISTS learner_rounds (
    ticker TEXT, grp TEXT, series TEXT, close_ts REAL, n INTEGER, raw REAL, learned REAL,
    PRIMARY KEY (ticker, grp)
);
CREATE TABLE IF NOT EXISTS learner_points (
    grp TEXT, close_ts REAL, ticker TEXT, p REAL, mid REAL, y INTEGER, w REAL
);
CREATE INDEX IF NOT EXISTS ix_lpoints ON learner_points(grp, close_ts);
CREATE INDEX IF NOT EXISTS ix_lrounds ON learner_rounds(grp, close_ts);
"""

_lock = threading.Lock()


def _logit(x: float, lo: float) -> float:
    x = min(max(x, lo), 1.0 - lo)
    return math.log(x / (1.0 - x))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def features(p: float, mid: float) -> tuple[float, float, float]:
    return 1.0, _logit(p, 1e-4), _logit(mid, 0.01)


def apply(params, p: float, mid: float) -> float:
    a, b, c = params
    _, lp, lm = features(p, mid)
    return min(max(_sigmoid(a + b * lp + c * lm), 0.001), 0.999)


def _solve3(m, v):
    """Solve a 3x3 linear system (Gaussian elimination with pivoting)."""
    a = [list(m[i]) + [v[i]] for i in range(3)]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(a[r][i]))
        a[i], a[piv] = a[piv], a[i]
        if abs(a[i][i]) < 1e-12:
            return None
        for r in range(3):
            if r != i:
                f = a[r][i] / a[i][i]
                for k in range(i, 4):
                    a[r][k] -= f * a[i][k]
    return [a[i][3] / a[i][i] for i in range(3)]


def fit(points, start=PRIOR, ridge: float = RIDGE, iters: int = 25):
    """Weighted logistic regression with a ridge pull towards PRIOR (Newton's method).

    points: iterable of (x1, x2, y, w) with x = logit(p_model), logit(mid).
    """
    pts = list(points)
    if not pts:
        return PRIOR
    th = list(start)
    for _ in range(iters):
        g = [ridge * (th[i] - PRIOR[i]) for i in range(3)]
        h = [[ridge if i == j else 0.0 for j in range(3)] for i in range(3)]
        for x1, x2, y, w in pts:
            p = _sigmoid(th[0] + th[1] * x1 + th[2] * x2)
            r = w * (p - y)
            s = w * p * (1 - p)
            x = (1.0, x1, x2)
            for i in range(3):
                g[i] += r * x[i]
                for j in range(i, 3):
                    h[i][j] += s * x[i] * x[j]
        for i in range(3):
            for j in range(i):
                h[i][j] = h[j][i]
        step = _solve3(h, g)
        if step is None:
            break
        th = [th[i] - step[i] for i in range(3)]
        if max(abs(s) for s in step) < 1e-7:
            break
    return tuple(min(max(th[i], BOUNDS[i][0]), BOUNDS[i][1]) for i in range(3))


def _clustered(rows) -> tuple[float | None, float | None]:
    """Mean of (learned - raw) per round and its standard error clustered by 15-min window."""
    win: dict[int, list[float]] = {}
    for close_ts, d in rows:
        win.setdefault(round(close_ts), []).append(d)
    n = sum(len(v) for v in win.values())
    if not n:
        return None, None
    m = sum(sum(v) for v in win.values()) / n
    g = len(win)
    if g < 2:
        return m, None
    var = sum(sum(d - m for d in v) ** 2 for v in win.values()) / n ** 2 * g / (g - 1)
    return m, var ** 0.5


class Learner:
    """One learner per evidence group: Practice + Real are pooled, Demo is separate."""

    def __init__(self, db_path: str, group: str = "pooled"):
        self.db_path = db_path
        self.group = group
        self.modes = GROUPS[group]
        self.params = PRIOR
        self.active = False
        self.status: dict = {}
        db = self._connect()
        try:
            self._reload(db)
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=15)
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        cols = {r[1] for r in db.execute("PRAGMA table_info(snapshots)")}
        if cols and "p_raw" not in cols:
            db.execute("ALTER TABLE snapshots ADD COLUMN p_raw REAL")
            db.commit()
        return db

    # ------------------------------------------------------------- use
    def adjust(self, p: float, yes_bid: float, yes_ask: float, fallback=None) -> float:
        """The probability the bot should use: learned when proven, else the raw model
        (or `fallback(p, yes_bid, yes_ask)`, e.g. the static market blend, when given)."""
        params, active = self.params, self.active     # one consistent read (refits swap these)
        if not active or not (0 < yes_bid <= yes_ask < 1):
            return fallback(p, yes_bid, yes_ask) if fallback else p
        return apply(params, p, (yes_bid + yes_ask) / 2)

    # ---------------------------------------------------------- learn
    def update(self, max_seconds: float = 60.0) -> int:
        """Score and learn from every finished round not seen yet. Returns rounds added.

        Safe to call from any thread, as often as wanted: does nothing when no round is new.
        """
        with _lock:
            db = self._connect()
            try:
                added = self._update(db, time.monotonic() + max_seconds)
                self._reload(db)
                return added
            finally:
                db.close()

    def _update(self, db: sqlite3.Connection, deadline: float) -> int:
        ph = ",".join("?" * len(self.modes))
        new = db.execute(
            f"SELECT ticker, MAX(series) AS series, MAX(close_ts) AS close_ts FROM round_scores "
            f"WHERE bucket=0 AND n>0 AND mode IN ({ph}) AND ticker NOT IN "
            f"(SELECT ticker FROM learner_rounds WHERE grp=?) GROUP BY ticker ORDER BY close_ts",
            (*self.modes, self.group)).fetchall() if self._has_round_scores(db) else []
        if not new:
            return 0
        windows: dict[int, list] = {}
        for r in new:
            windows.setdefault(round(r["close_ts"]), []).append(r)
        order = sorted(windows)
        refit_every = 1 if len(order) <= BACKLOG_REFIT_EVERY else BACKLOG_REFIT_EVERY
        params = self._state(db)[0]
        added = 0
        for i, w in enumerate(order, 1):
            for r in windows[w]:
                rows = db.execute(
                    f"SELECT COALESCE(p_raw, p_model) AS p, yes_bid, yes_ask, result FROM snapshots "
                    f"WHERE ticker=? AND result IN ('yes','no') AND COALESCE(mode,'paper') IN ({ph}) "
                    f"AND yes_bid>0 AND yes_ask>=yes_bid AND yes_ask<1 AND COALESCE(p_raw, p_model) IS NOT NULL ORDER BY ts",
                    (r["ticker"], *self.modes)).fetchall()
                if not rows:
                    db.execute("INSERT OR REPLACE INTO learner_rounds VALUES (?,?,?,?,0,NULL,NULL)",
                               (r["ticker"], self.group, r["series"], r["close_ts"]))
                    continue
                y = 1 if rows[0]["result"] == "yes" else 0
                raw = learned = 0.0
                for s in rows:
                    mid = (s["yes_bid"] + s["yes_ask"]) / 2
                    raw += (s["p"] - y) ** 2
                    learned += (apply(params, s["p"], mid) - y) ** 2   # scored BEFORE learning it
                n = len(rows)
                db.execute("INSERT OR REPLACE INTO learner_rounds VALUES (?,?,?,?,?,?,?)",
                           (r["ticker"], self.group, r["series"], r["close_ts"], n, raw / n, learned / n))
                step = max(1, n // POINTS_PER_ROUND)
                sample = rows[::step][:POINTS_PER_ROUND]
                db.executemany("INSERT INTO learner_points VALUES (?,?,?,?,?,?,?)",
                               [(self.group, r["close_ts"], r["ticker"], s["p"],
                                 (s["yes_bid"] + s["yes_ask"]) / 2, y, 1.0 / len(sample)) for s in sample])
                added += 1
            if i % refit_every == 0 or i == len(order):
                params = self._refit(db, params)
            db.commit()
            if time.monotonic() > deadline:      # finish the rest on the next call
                params = self._refit(db, params)
                db.commit()
                break
        return added

    @staticmethod
    def _has_round_scores(db) -> bool:
        return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='round_scores'").fetchone())

    def _refit(self, db: sqlite3.Connection, start) -> tuple:
        rows = db.execute("SELECT close_ts, p, mid, y, w FROM learner_points WHERE grp=? "
                          "ORDER BY close_ts DESC LIMIT ?", (self.group, MAX_POINTS)).fetchall()
        if not rows:
            return PRIOR
        latest = rows[0]["close_ts"]
        pts = []
        for r in rows:
            decay = 0.5 ** ((latest - r["close_ts"]) / HALF_LIFE_S)
            _, x1, x2 = features(r["p"], r["mid"])
            pts.append((x1, x2, r["y"], r["w"] * decay))
        params = fit(pts, start=start)
        rounds = db.execute("SELECT COUNT(*) FROM learner_rounds WHERE grp=? AND n>0",
                            (self.group,)).fetchone()[0]
        db.execute("INSERT OR REPLACE INTO learner_state VALUES (?,?,?,?,?,?)",
                   (self.group, *params, rounds, time.time()))
        # keep the training table bounded
        db.execute("DELETE FROM learner_points WHERE grp=? AND close_ts < (SELECT MIN(close_ts) FROM "
                   "(SELECT close_ts FROM learner_points WHERE grp=? ORDER BY close_ts DESC LIMIT ?))",
                   (self.group, self.group, MAX_POINTS))
        return params

    def _state(self, db) -> tuple[tuple, int, float | None]:
        r = db.execute("SELECT a, b, c, rounds, updated FROM learner_state WHERE grp=?",
                       (self.group,)).fetchone()
        if not r:
            return PRIOR, 0, None
        return (r["a"], r["b"], r["c"]), r["rounds"], r["updated"]

    def _reload(self, db: sqlite3.Connection) -> None:
        params, rounds, updated = self._state(db)
        ev = db.execute("SELECT close_ts, learned - raw AS d FROM learner_rounds WHERE grp=? AND n>0 "
                        "ORDER BY close_ts DESC LIMIT ?", (self.group, EVIDENCE_ROUNDS)).fetchall()
        raw = db.execute("SELECT AVG(raw), AVG(learned) FROM (SELECT raw, learned FROM learner_rounds "
                         "WHERE grp=? AND n>0 ORDER BY close_ts DESC LIMIT ?)",
                         (self.group, EVIDENCE_ROUNDS)).fetchone()
        diff, se = _clustered([(r["close_ts"], r["d"]) for r in ev])
        proven = (len(ev) >= MIN_ROUNDS and diff is not None and se is not None
                  and diff + 1.96 * se < 0)
        self.params, self.active = params, proven
        gain = (-diff / raw[0]) if diff is not None and raw[0] else None
        self.status = {
            "rounds": len(ev), "total_rounds": rounds, "min": MIN_ROUNDS, "active": proven,
            "diff": diff, "se": se, "gain": gain, "raw": raw[0], "learned": raw[1],
            "params": {"a": params[0], "b": params[1], "c": params[2]}, "updated": updated,
        }


def update_all(db_path: str, max_seconds: float = 60.0) -> int:
    """Learn from new rounds in every group (used by the app while the bot is stopped)."""
    return sum(Learner(db_path, g).update(max_seconds) for g in GROUPS)
