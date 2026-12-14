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
CREATE TABLE IF NOT EXISTS exits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, mode TEXT, series TEXT, ticker TEXT, buy_yes INTEGER,
    count INTEGER, price REAL, fee REAL, p_hold REAL, p_hold_hi REAL, tau REAL, order_id TEXT
);
CREATE TABLE IF NOT EXISTS basis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, series TEXT, ticker TEXT UNIQUE, feed_avg REAL, settle_value REAL, bps REAL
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
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(trades)")}
        # closed: contracts sold early; exit_proceeds: cash from those sales after fees
        for name, decl in (("closed", "INTEGER DEFAULT 0"), ("exit_proceeds", "REAL DEFAULT 0")):
            if name not in cols:
                self.db.execute(f"ALTER TABLE trades ADD COLUMN {name} {decl}")
        # which mode recorded each model measurement (older rows were Practice)
        if "mode" not in {r[1] for r in self.db.execute("PRAGMA table_info(snapshots)")}:
            self.db.execute("ALTER TABLE snapshots ADD COLUMN mode TEXT")
        self.db.commit()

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
            held = t["count"] - t["closed"]
            pnl = t["exit_proceeds"] + (held if won else 0.0) - t["count"] * t["price"] - t["fee"]
            self.db.execute("UPDATE trades SET status='settled', result=?, pnl=? WHERE id=?",
                            (result, pnl, t["id"]))
        self.db.execute("UPDATE snapshots SET result=? WHERE ticker=? AND result IS NULL",
                        (result, ticker))
        self.db.commit()
        return trades

    def record_exit(self, *, ts: float, mode: str, series: str, ticker: str, buy_yes: int,
                    count: int, price: float, fee: float, p_hold: float, p_hold_hi: float,
                    tau: float, order_id: str) -> list[dict]:
        """Book an early sale of `count` contracts, oldest entries first.

        Returns the entries that are now fully sold, with their final P&L.
        """
        self.db.execute(
            "INSERT INTO exits (ts,mode,series,ticker,buy_yes,count,price,fee,p_hold,p_hold_hi,tau,order_id)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts, mode, series, ticker, buy_yes, count, price, fee, p_hold, p_hold_hi, tau, order_id))
        rows = self.db.execute(
            "SELECT * FROM trades WHERE ticker=? AND mode=? AND buy_yes=? AND status='open' "
            "AND count>closed ORDER BY ts", (ticker, mode, buy_yes)).fetchall()
        left, done = count, []
        for t in rows:
            if left <= 0:
                break
            k = min(left, t["count"] - t["closed"])
            left -= k
            closed = t["closed"] + k
            proceeds = t["exit_proceeds"] + k * price - fee * k / count
            if closed >= t["count"]:
                pnl = proceeds - t["count"] * t["price"] - t["fee"]
                self.db.execute("UPDATE trades SET closed=?, exit_proceeds=?, status='settled', "
                                "result='sold', pnl=? WHERE id=?", (closed, proceeds, pnl, t["id"]))
                done.append({**dict(t), "pnl": pnl})
            else:
                self.db.execute("UPDATE trades SET closed=?, exit_proceeds=? WHERE id=?",
                                (closed, proceeds, t["id"]))
        self.db.commit()
        return done

    def record_basis(self, ts: float, series: str, ticker: str, feed_avg: float,
                     settle_value: float) -> float:
        bps = (feed_avg - settle_value) / settle_value * 1e4
        self.db.execute("INSERT OR IGNORE INTO basis (ts,series,ticker,feed_avg,settle_value,bps) "
                        "VALUES (?,?,?,?,?,?)", (ts, series, ticker, feed_avg, settle_value, bps))
        self.db.commit()
        return bps

    def basis_stats(self, series: str, last_n: int = 100) -> tuple[float, float, int]:
        """(mean, standard deviation, count) of the feed-vs-settlement gap in bps."""
        rows = [r[0] for r in self.db.execute(
            "SELECT bps FROM basis WHERE series=? ORDER BY ts DESC LIMIT ?", (series, last_n))]
        if not rows:
            return 0.0, 0.0, 0
        mean = sum(rows) / len(rows)
        var = sum((x - mean) ** 2 for x in rows) / max(len(rows) - 1, 1)
        return mean, var ** 0.5, len(rows)

    # ----------------------------------------------------------------- reads
    def market_exposure(self, ticker: str) -> tuple[float, int, float, int | None]:
        """(cost, entries, last_entry_ts, direction still held: 1 yes / 0 no / None)."""
        r = self.db.execute(
            "SELECT COALESCE(SUM(count*price+fee),0), COUNT(*), COALESCE(MAX(ts),0) "
            "FROM trades WHERE ticker=?", (ticker,)).fetchone()
        d = self.db.execute("SELECT MAX(buy_yes) FROM trades WHERE ticker=? AND status='open' "
                            "AND count>closed", (ticker,)).fetchone()[0]
        return r[0], r[1], r[2], d

    def holding(self, ticker: str, mode: str) -> tuple[int, int | None, float]:
        """(contracts still held, 1 yes / 0 no / None, their cost incl. entry fees)."""
        r = self.db.execute(
            "SELECT COALESCE(SUM(count-closed),0), MAX(buy_yes), "
            "COALESCE(SUM((count-closed)*(price+fee*1.0/count)),0) FROM trades "
            "WHERE ticker=? AND mode=? AND status='open' AND count>closed", (ticker, mode)).fetchone()
        return int(r[0]), r[1], r[2]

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
            "SELECT COALESCE(SUM(count*price+fee-exit_proceeds),0) FROM trades "
            "WHERE status='open' AND mode=?", (mode,)).fetchone()[0]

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
            "SELECT COUNT(*), COALESCE(SUM(count*price+fee-exit_proceeds),0) FROM trades "
            "WHERE status='open' AND mode=?", (mode,)).fetchone()
        x = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(pnl),0) FROM trades WHERE result='sold' AND mode=?",
            (mode,)).fetchone()
        exp = self.db.execute(
            "SELECT COALESCE(SUM(count*(CASE WHEN buy_yes=1 THEN p_model ELSE 1-p_model END)"
            " - count*price - fee),0) FROM trades WHERE status='settled' AND mode=?",
            (mode,)).fetchone()[0]
        return {"settled": r[0], "pnl": r[1], "wins": r[2], "open": o[0], "open_cost": o[1],
                "sold_early": x[0], "sold_early_pnl": x[1],
                "today": self.realized_pnl_since(utc_day_start(), mode), "expected": exp}

    def recent_trades(self, mode: str, limit: int = 300) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM trades WHERE mode=? ORDER BY ts DESC LIMIT ?", (mode, limit)).fetchall()

    def position(self, ticker: str, mode: str) -> tuple[int, int | None, float]:
        """(contracts still held, 1=UP/0=DOWN/None, their cost) in a market."""
        return self.holding(ticker, mode)

    def sold_in(self, ticker: str, mode: str) -> tuple[int, float]:
        """(contracts sold early, cash received) in a market."""
        r = self.db.execute("SELECT COALESCE(SUM(count),0), COALESCE(SUM(count*price-fee),0) "
                            "FROM exits WHERE ticker=? AND mode=?", (ticker, mode)).fetchone()
        return int(r[0]), r[1]

    def calibration(self, mode: str | None = None) -> dict:
        where = "" if mode is None else " AND COALESCE(mode,'paper')=?"
        rows = self.db.execute(
            "SELECT p_model, (yes_bid+yes_ask)/2 AS mid, result FROM snapshots "
            "WHERE result IN ('yes','no') AND yes_bid>0 AND yes_ask>0" + where,
            () if mode is None else (mode,)).fetchall()
        if not rows:
            return {"n": 0, "model": None, "market": None}
        y = [1.0 if r["result"] == "yes" else 0.0 for r in rows]
        return {"n": len(rows),
                "model": sum((r["p_model"] - v) ** 2 for r, v in zip(rows, y)) / len(rows),
                "market": sum((r["mid"] - v) ** 2 for r, v in zip(rows, y)) / len(rows)}

    # ------------------------------------------------------------ trade history
    RESULT_SQL = {
        "open": "status='open'",
        "won": "status='settled' AND COALESCE(result,'')<>'sold' AND pnl>0",
        "lost": "status='settled' AND COALESCE(result,'')<>'sold' AND pnl<=0",
        "sold": "result='sold' OR closed>0",
        "finished": "status='settled'",
    }

    def query_trades(self, mode: str | None = None, start: float | None = None,
                     end: float | None = None, series: list[str] | None = None,
                     side: str | None = None, result: str | None = None, search: str = "",
                     limit: int = 200, offset: int = 0) -> dict:
        """Filtered trade history, newest first, with totals over everything that matches.

        mode None = every mode. side 'up'/'down'. result: open, won, lost, sold, finished.
        search matches the market ticker (e.g. '1915' or 'KXBTC15M-26DEC13').
        """
        where, args = ["1=1"], []
        if mode:
            where.append("mode=?"); args.append(mode)
        if start is not None:
            where.append("ts>=?"); args.append(start)
        if end is not None:
            where.append("ts<?"); args.append(end)
        if series:
            where.append(f"series IN ({','.join('?' * len(series))})"); args += list(series)
        if side in ("up", "down"):
            where.append("buy_yes=?"); args.append(1 if side == "up" else 0)
        if result in self.RESULT_SQL:
            where.append(f"({self.RESULT_SQL[result]})")
        if search.strip():
            where.append("ticker LIKE ?"); args.append(f"%{search.strip().upper()}%")
        w = " AND ".join(where)
        rows = self.db.execute(f"SELECT * FROM trades WHERE {w} ORDER BY ts DESC LIMIT ? OFFSET ?",
                               (*args, int(limit), int(offset))).fetchall()
        t = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(count*price+fee),0), "
            "COALESCE(SUM(CASE WHEN status='settled' THEN pnl END),0), "
            "COALESCE(SUM(CASE WHEN status='settled' THEN 1 ELSE 0 END),0), "
            "COALESCE(SUM(CASE WHEN status='settled' AND pnl>0 THEN 1 ELSE 0 END),0), "
            f"COALESCE(SUM(fee),0) FROM trades WHERE {w}", args).fetchone()
        return {"rows": [dict(r) for r in rows],
                "totals": {"count": t[0], "staked": t[1], "pnl": t[2], "finished": t[3],
                           "wins": t[4], "fees": t[5]}}
