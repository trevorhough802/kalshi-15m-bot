"""SQLite ledger: trades, calibration snapshots, settlement."""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, mode TEXT, series TEXT, ticker TEXT, close_ts REAL,
    buy_yes INTEGER, count INTEGER, price REAL, fee REAL,
    p_model REAL, edge REAL, tau REAL, order_id TEXT,
    status TEXT DEFAULT 'open', result TEXT, pnl REAL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, series TEXT, ticker TEXT, close_ts REAL, tau REAL,
    spot REAL, strike REAL, sigma REAL, p_model REAL,
    yes_bid REAL, yes_ask REAL, result TEXT
);
CREATE INDEX IF NOT EXISTS ix_trades_ticker ON trades(ticker);
CREATE INDEX IF NOT EXISTS ix_snap_ticker ON snapshots(ticker);
"""


def utc_day_start() -> float:
    d = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return d.timestamp()


class Ledger:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---------------------------------------------------------------- writes
    def record_trade(self, **t) -> None:
        cols = ",".join(t)
        self.db.execute(f"INSERT INTO trades ({cols}) VALUES ({','.join('?' * len(t))})",
                        tuple(t.values()))
        self.db.commit()

    def record_snapshot(self, **s) -> None:
        cols = ",".join(s)
        self.db.execute(f"INSERT INTO snapshots ({cols}) VALUES ({','.join('?' * len(s))})",
                        tuple(s.values()))
        self.db.commit()

    def unsettled_tickers(self, now: float, grace_s: float = 15.0) -> list[str]:
        rows = self.db.execute(
            "SELECT DISTINCT ticker FROM trades WHERE status='open' AND close_ts < ? "
            "UNION SELECT DISTINCT ticker FROM snapshots WHERE result IS NULL AND close_ts < ?",
            (now - grace_s, now - grace_s)).fetchall()
        return [r[0] for r in rows]

    def settle(self, ticker: str, result: str) -> list[sqlite3.Row]:
        """result is 'yes' or 'no'. Returns the newly settled trades."""
        trades = self.db.execute(
            "SELECT * FROM trades WHERE ticker=? AND status='open'", (ticker,)).fetchall()
        for t in trades:
            won = (result == "yes") == bool(t["buy_yes"])
            pnl = (t["count"] if won else 0.0) - t["count"] * t["price"] - t["fee"]
            self.db.execute("UPDATE trades SET status='settled', result=?, pnl=? WHERE id=?",
                            (result, pnl, t["id"]))
        self.db.execute("UPDATE snapshots SET result=? WHERE ticker=? AND result IS NULL",
                        (result, ticker))
        self.db.commit()
        return trades

    # ----------------------------------------------------------------- reads
    def market_exposure(self, ticker: str) -> tuple[float, int, float, int | None]:
        """(cost, entries, last_entry_ts, direction: 1 yes / 0 no / None)."""
        r = self.db.execute(
            "SELECT COALESCE(SUM(count*price+fee),0), COUNT(*), COALESCE(MAX(ts),0), "
            "MAX(buy_yes) FROM trades WHERE ticker=?", (ticker,)).fetchone()
        return r[0], r[1], r[2], r[3]

    def window_cost(self, close_ts: float) -> float:
        return self.db.execute(
            "SELECT COALESCE(SUM(count*price+fee),0) FROM trades WHERE ABS(close_ts-?)<1",
            (close_ts,)).fetchone()[0]

    def realized_pnl_since(self, ts: float, mode: str) -> float:
        return self.db.execute(
            "SELECT COALESCE(SUM(pnl),0) FROM trades WHERE status='settled' AND ts>=? AND mode=?",
            (ts, mode)).fetchone()[0]

    def open_cost(self, mode: str) -> float:
        return self.db.execute(
            "SELECT COALESCE(SUM(count*price+fee),0) FROM trades WHERE status='open' AND mode=?",
            (mode,)).fetchone()[0]

    def total_realized(self, mode: str) -> float:
        return self.db.execute(
            "SELECT COALESCE(SUM(pnl),0) FROM trades WHERE status='settled' AND mode=?",
            (mode,)).fetchone()[0]

    # ---------------------------------------------------------------- report
    def report(self) -> str:
        out = []
        for mode in ("paper", "demo", "live"):
            r = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(pnl),0), COALESCE(SUM(count*price+fee),0), "
                "COALESCE(SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END),0), COALESCE(SUM(fee),0) "
                "FROM trades WHERE status='settled' AND mode=?", (mode,)).fetchone()
            n_open = self.db.execute(
                "SELECT COUNT(*) FROM trades WHERE status='open' AND mode=?", (mode,)).fetchone()[0]
            if r[0] or n_open:
                roi = r[1] / r[2] * 100 if r[2] else 0.0
                out.append(f"[{mode}] settled trades: {r[0]}  wins: {r[3]}  "
                           f"P&L: ${r[1]:+.2f}  staked: ${r[2]:.2f}  ROI: {roi:+.1f}%  "
                           f"fees: ${r[4]:.2f}  open: {n_open}")
                exp = self.db.execute(
                    "SELECT COALESCE(SUM(count*(CASE WHEN buy_yes=1 THEN p_model ELSE 1-p_model END)"
                    " - count*price - fee),0) FROM trades WHERE status='settled' AND mode=?",
                    (mode,)).fetchone()[0]
                out.append(f"         model-expected P&L on the same trades: ${exp:+.2f}")

        rows = self.db.execute(
            "SELECT tau, p_model, (yes_bid+yes_ask)/2 AS mid, result FROM snapshots "
            "WHERE result IN ('yes','no') AND yes_bid>0 AND yes_ask>0").fetchall()
        if rows:
            out.append("")
            out.append("Calibration (Brier score, lower is better) - model vs. Kalshi mid:")
            buckets = [(0, 120, "<2m"), (120, 300, "2-5m"), (300, 600, "5-10m"), (600, 900, "10-15m")]
            for lo, hi, name in buckets + [(0, 1e9, "all")]:
                sel = [x for x in rows if lo <= x["tau"] < hi]
                if not sel:
                    continue
                y = [1.0 if x["result"] == "yes" else 0.0 for x in sel]
                bm = sum((x["p_model"] - yi) ** 2 for x, yi in zip(sel, y)) / len(sel)
                bk = sum((x["mid"] - yi) ** 2 for x, yi in zip(sel, y)) / len(sel)
                tag = "model better" if bm < bk else "market better"
                out.append(f"  {name:>7}: n={len(sel):5d}  model={bm:.4f}  market={bk:.4f}  ({tag})")
        if not out:
            out.append("No data yet. Run the bot in paper mode for a few hours first.")
        return "\n".join(out)

    # ------------------------------------------------------------ GUI queries
    def summary(self, mode: str) -> dict:
        r = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(pnl),0), COALESCE(SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END),0) "
            "FROM trades WHERE status='settled' AND mode=?", (mode,)).fetchone()
        o = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(count*price+fee),0) FROM trades "
            "WHERE status='open' AND mode=?", (mode,)).fetchone()
        exp = self.db.execute(
            "SELECT COALESCE(SUM(count*(CASE WHEN buy_yes=1 THEN p_model ELSE 1-p_model END)"
            " - count*price - fee),0) FROM trades WHERE status='settled' AND mode=?",
            (mode,)).fetchone()[0]
        return {"settled": r[0], "pnl": r[1], "wins": r[2], "open": o[0], "open_cost": o[1],
                "today": self.realized_pnl_since(utc_day_start(), mode), "expected": exp}

    def recent_trades(self, mode: str, limit: int = 300) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM trades WHERE mode=? ORDER BY ts DESC LIMIT ?", (mode, limit)).fetchall()

    def position(self, ticker: str, mode: str) -> tuple[int, int | None, float]:
        """(contracts, 1=UP/0=DOWN/None, total cost) held in a market."""
        r = self.db.execute(
            "SELECT COALESCE(SUM(count),0), MAX(buy_yes), COALESCE(SUM(count*price+fee),0) "
            "FROM trades WHERE ticker=? AND mode=?", (ticker, mode)).fetchone()
        return int(r[0]), r[1], r[2]

    def calibration(self) -> dict:
        rows = self.db.execute(
            "SELECT p_model, (yes_bid+yes_ask)/2 AS mid, result FROM snapshots "
            "WHERE result IN ('yes','no') AND yes_bid>0 AND yes_ask>0").fetchall()
        if not rows:
            return {"n": 0, "model": None, "market": None}
        y = [1.0 if r["result"] == "yes" else 0.0 for r in rows]
        return {"n": len(rows),
                "model": sum((r["p_model"] - v) ** 2 for r, v in zip(rows, y)) / len(rows),
                "market": sum((r["mid"] - v) ** 2 for r, v in zip(rows, y)) / len(rows)}
