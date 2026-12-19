"""Backtest the 15-minute up/down model on historical settled Kalshi markets.

Public, unauthenticated data only (Kalshi markets + candlesticks, Coinbase 1-minute candles).
No lookahead: at time T = close - tau only Coinbase candles that ended at or before T are used.
Limitation: history has no per-second prints, so the live 5-second realized-vol blend and the
settlement-minute running average are not reproduced; evaluate at tau >= 60s only.

Usage:  python tools/backtest.py [--days 8] [--refresh] [--variant NAME ...]
Split:  chronological, tune on the oldest 70% of markets, report on the newest 30%.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kalshi_bot.model import prob_yes  # noqa: E402

KAL = "https://api.elections.kalshi.com/trade-api/v2"
CB = "https://api.exchange.coinbase.com"
SERIES = {"KXBTC15M": "BTC-USD", "KXETH15M": "ETH-USD", "KXSOL15M": "SOL-USD", "KXXRP15M": "XRP-USD"}
CACHE = os.path.join(os.path.dirname(__file__), "cache")
TAUS = (600, 300, 120, 60)
EPS = 1e-4
S = requests.Session()


def ts(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def cached(name: str, fn):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    data = fn()
    with open(path, "w") as f:
        json.dump(data, f)
    time.sleep(0.2)
    return data


def get(url, params, tries=4):
    for i in range(tries):
        r = S.get(url, params=params, timeout=15)
        if r.status_code == 429:
            time.sleep(2 * (i + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("rate limited: " + url)


def settled_markets(series: str, since: int) -> list[dict]:
    out, cursor = [], None
    while True:
        p = {"series_ticker": series, "status": "settled", "limit": 200}
        if cursor:
            p["cursor"] = cursor
        d = get(f"{KAL}/markets", p)
        time.sleep(0.2)
        for m in d["markets"]:
            if m.get("result") in ("yes", "no") and m.get("floor_strike") is not None:
                if ts(m["close_time"]) >= since:
                    out.append({"ticker": m["ticker"], "strike": float(m["floor_strike"]),
                                "open": ts(m["open_time"]), "close": ts(m["close_time"]),
                                "yes": m["result"] == "yes"})
        cursor = d.get("cursor")
        if not d["markets"] or not cursor or min(ts(m["close_time"]) for m in d["markets"]) < since:
            break
    return sorted(out, key=lambda m: m["close"])


def coinbase_candles(product: str, start: int, end: int) -> dict[int, list]:
    """minute-start timestamp -> [low, high, open, close]."""
    out = {}
    t = start - start % 60
    while t < end:
        t2 = min(t + 300 * 60, end)
        def fetch(t=t, t2=t2):
            return get(f"{CB}/products/{product}/candles",
                       {"granularity": 60, "start": datetime.fromtimestamp(t, timezone.utc).isoformat(),
                        "end": datetime.fromtimestamp(t2, timezone.utc).isoformat()})
        for c in cached(f"cb2_{product}_{t}_{t2}.json", fetch):
            out[int(c[0])] = c[1:5]
        t = t2
    return out


def kalshi_mid(series: str, m: dict) -> dict[int, float]:
    """tau -> market-implied P(yes) from 1-minute candlesticks (bid/ask close mid)."""
    def fetch():
        return get(f"{KAL}/series/{series}/markets/{m['ticker']}/candlesticks",
                   {"start_ts": m["open"], "end_ts": m["close"], "period_interval": 1})
    d = cached(f"kc_{m['ticker']}.json", fetch)
    by_end = {}
    for c in d.get("candlesticks", []):
        try:
            b = float(c["yes_bid"]["close_dollars"])
            a = float(c["yes_ask"]["close_dollars"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 < b < a <= 1 and a - b <= 0.10:
            by_end[int(c["end_period_ts"])] = (a + b) / 2
    return {tau: by_end[m["close"] - tau] for tau in TAUS if (m["close"] - tau) in by_end}


def ewma_sigma(closes: list[float], lam: float = 0.94) -> float | None:
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(rets) < 10:
        return None
    var = sum(x * x for x in rets[:10]) / 10.0
    for x in rets[10:]:
        var = lam * var + (1 - lam) * x * x
    return max(math.sqrt(var / 60.0), 0.20 / math.sqrt(365 * 86400))


def build_rows(days: int, refresh: bool = False) -> list[dict]:
    since = int(time.time()) - days * 86400
    rows = []
    for series, product in SERIES.items():
        mk = cached(f"mk_{series}_{datetime.now(timezone.utc):%Y%m%d%H}_{days}.json",
                    lambda s=series: settled_markets(s, since))
        if not mk:
            continue
        cb = coinbase_candles(product, mk[0]["open"] - 100 * 60, mk[-1]["close"] + 120)
        for m in mk:
            mids = kalshi_mid(series, m)
            for tau in TAUS:
                T = m["close"] - tau
                last = T - 60                     # start of the last fully completed minute
                if last not in cb:
                    continue
                closes = [cb[t][3] for t in range(last - 89 * 60, last + 1, 60) if t in cb]
                if len(closes) < 40:
                    continue
                sig = ewma_sigma(closes)
                if sig is None:
                    continue
                rows.append({"coin": series[2:5], "t": m["close"], "tau": tau, "strike": m["strike"],
                             "spot": closes[-1], "sig": sig, "y": 1 if m["yes"] else 0,
                             "mkt": mids.get(tau),
                             "ret5": math.log(closes[-1] / closes[-6]) if len(closes) > 6 else 0.0})
    return rows


# ------------------------------------------------------------------ metrics
def clip(p):
    return min(max(p, EPS), 1 - EPS)


def brier(ps, ys):
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ys)


def logloss(ps, ys):
    return -sum(math.log(clip(p)) if y else math.log(1 - clip(p)) for p, y in zip(ps, ys)) / len(ys)


def calib(ps, ys, bins=10):
    out = []
    for i in range(bins):
        sel = [(p, y) for p, y in zip(ps, ys) if i / bins <= p < (i + 1) / bins or (i == bins - 1 and p == 1)]
        if sel:
            out.append((i / bins, len(sel), sum(p for p, _ in sel) / len(sel), sum(y for _, y in sel) / len(sel)))
    return out


def calib_error(ps, ys, bins=10):
    """Weighted mean |predicted - actual| over bins."""
    c = calib(ps, ys, bins)
    n = sum(x[1] for x in c)
    return sum(x[1] * abs(x[2] - x[3]) for x in c) / n if n else 0.0


# ------------------------------------------------------------------ variants
def base(r, mult=1.15, basis=2.0):
    return prob_yes(r["spot"], r["strike"], r["tau"], r["sig"] * mult, None, basis)


VARIANTS = {"baseline": lambda r: base(r)}


def report(name, rows, pred):
    ps = [clip(pred(r)) for r in rows]
    ys = [r["y"] for r in rows]
    line = f"{name:<22} n={len(rows):5d} brier={brier(ps, ys):.4f} logloss={logloss(ps, ys):.4f} calErr={calib_error(ps, ys):.4f}"
    print(line)
    return ps


def split(rows):
    times = sorted({r["t"] for r in rows})
    cut = times[int(len(times) * 0.7)]
    return [r for r in rows if r["t"] < cut], [r for r in rows if r["t"] >= cut]


def full_report(rows, pred, label):
    print(f"\n=== {label} ===")
    report("ALL", rows, pred)
    for tau in TAUS:
        report(f"tau={tau}", [r for r in rows if r["tau"] == tau], pred)
    for coin in sorted({r["coin"] for r in rows}):
        report(coin, [r for r in rows if r["coin"] == coin], pred)
    mk = [r for r in rows if r["mkt"] is not None]
    if mk:
        report("market(implied)", mk, lambda r: r["mkt"])
        report("model same rows", mk, pred)
    ps = [clip(pred(r)) for r in rows]
    print("calibration (bin_lo, n, mean_pred, actual):")
    for b in calib(ps, [r["y"] for r in rows]):
        print(f"  {b[0]:.1f} {b[1]:5d} {b[2]:.3f} {b[3]:.3f}")


def tune_mult(train, grid=(0.8, 0.9, 1.0, 1.1, 1.15, 1.25, 1.4, 1.6)):
    ys = [r["y"] for r in train]
    return min(grid, key=lambda m: logloss([clip(base(r, m)) for r in train], ys))


def fit_platt(train, mult=1.15, iters=300):
    """p' = sigmoid(a * logit(p) + b), fitted by gradient descent on train log loss."""
    xs = [math.log(clip(base(r, mult)) / (1 - clip(base(r, mult)))) for r in train]
    ys = [r["y"] for r in train]
    a, b = 1.0, 0.0
    for _ in range(iters):
        ga = gb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a * x + b)))
            ga += (p - y) * x
            gb += (p - y)
        a -= 0.5 * ga / len(xs)
        b -= 0.5 * gb / len(xs)
    return a, b


def t4_cdf(x):
    """CDF of Student-t with 4 degrees of freedom (closed form)."""
    u = 1 + x * x / 4
    return 0.5 + 0.375 * x / math.sqrt(u) * (1 - x * x / (12 * u))


def student_t(r, mult, basis=2.0):
    """Same mean/variance as the normal model but fat (t4) tails, rescaled to unit variance."""
    from kalshi_bot.model import AVG_WINDOW_S
    tau, spot = r["tau"], r["spot"]
    var = (r["sig"] * mult * spot) ** 2 * (max(tau - AVG_WINDOW_S, 0) + min(tau, AVG_WINDOW_S) / 3.0)
    var += (basis * 1e-4 * spot) ** 2
    z = (r["strike"] - spot) / math.sqrt(var)
    return 1.0 - t4_cdf(z * math.sqrt(2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=8)
    a = ap.parse_args()
    rows = build_rows(a.days)
    train, test = split(rows)
    print(f"rows={len(rows)} train={len(train)} heldout={len(test)}")
    full_report(test, VARIANTS["baseline"], "HELD-OUT baseline (mult 1.15)")
    m = tune_mult(train)
    print(f"\ntuned vol multiplier on train: {m}")
    full_report(test, lambda r: base(r, m), f"HELD-OUT tuned mult {m}")
    a, b = fit_platt(train)
    print(f"\nPlatt on train: a={a:.3f} b={b:.3f}")
    def platt(r):
        p = clip(base(r))
        return 1 / (1 + math.exp(-(a * math.log(p / (1 - p)) + b)))
    full_report(test, platt, "HELD-OUT platt")
    ys_tr = [r["y"] for r in train]
    mt = min((0.8, 0.9, 1.0, 1.1, 1.15, 1.25, 1.4),
             key=lambda k: logloss([clip(student_t(r, k)) for r in train], ys_tr))
    print(f"\nt4 tuned multiplier on train: {mt}")
    full_report(test, lambda r: student_t(r, mt), f"HELD-OUT student-t4 mult {mt}")


if __name__ == "__main__":
    main()
