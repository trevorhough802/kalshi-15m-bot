"""Backtest the fair-value model on historical settled Kalshi 15m markets.

Public, unauthenticated data only (Kalshi markets list, Coinbase 1-minute candles).
No lookahead: at time-to-close tau the model sees only candles that have completed
by then (spot = close of the last completed 1-min candle, so up to 60s stale).
Chronological split: oldest 70% = train (tuning allowed), newest 30% = held out.

    python tools/backtest.py [--days 14] [--coins BTC,ETH,SOL,XRP]
"""
from __future__ import annotations

import argparse, bisect, hashlib, json, math, os, sys, time
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kalshi_bot.model import prob_yes  # noqa: E402

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
CB = "https://api.exchange.coinbase.com"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
COINS = {"BTC": "KXBTC15M", "ETH": "KXETH15M", "SOL": "KXSOL15M", "XRP": "KXXRP15M"}
TAUS = (600, 300, 120, 60)
LAMBDA_FLOOR_ANNUAL = 0.20


def _cached_get(url, params):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    path = os.path.join(CACHE, f"bt_{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    time.sleep(0.2)
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def fetch_markets(series, max_n):
    out, cursor = [], None
    while len(out) < max_n:
        params = {"series_ticker": series, "status": "settled", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        # cursor pages are not cached by content hash issues: cache keyed on params, fine
        d = _cached_get(f"{KALSHI}/markets", params)
        for m in d.get("markets", []):
            if m.get("result") in ("yes", "no") and m.get("floor_strike") is not None:
                out.append({"ticker": m["ticker"], "strike": float(m["floor_strike"]),
                            "open": _ts(m["open_time"]), "close": _ts(m["close_time"]),
                            "yes": m["result"] == "yes"})
        cursor = d.get("cursor")
        if not cursor or not d.get("markets"):
            break
    return sorted(out, key=lambda m: m["close"])[-max_n:]


def fetch_candles(product, start, end):
    """Return sorted list of (t, close) 1-minute candles covering [start, end]."""
    seen = {}
    t = int(start) // 18000 * 18000
    while t < end:
        t2 = t + 18000
        d = _cached_get(f"{CB}/products/{product}/candles",
                        {"granularity": 60, "start": datetime.fromtimestamp(t, timezone.utc).isoformat(),
                         "end": datetime.fromtimestamp(t2, timezone.utc).isoformat()})
        for c in d:
            seen[c[0]] = c[4]
        t = t2
    return sorted(seen.items())


def ewma_sigma(closes, lam=0.94, lookback=90):
    closes = closes[-lookback:]
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(rets) < 10:
        return None
    var = sum(x * x for x in rets[:10]) / 10.0
    for x in rets[10:]:
        var = lam * var + (1 - lam) * x * x
    floor = LAMBDA_FLOOR_ANNUAL / math.sqrt(365 * 86400)
    return max(math.sqrt(var / 60.0), floor)


def build_samples(coin, days):
    markets = fetch_markets(COINS[coin], days * 96)
    if not markets:
        return []
    candles = fetch_candles(f"{coin}-USD", markets[0]["close"] - 7200, markets[-1]["close"] + 60)
    ts = [c[0] for c in candles]
    cl = [c[1] for c in candles]
    rows = []
    for m in markets:
        for tau in TAUS:
            t = m["close"] - tau
            i = bisect.bisect_right(ts, t - 60) - 1  # last candle fully complete at t
            if i < 30 or ts[i] < t - 180:
                continue
            sig = ewma_sigma(cl[:i + 1])
            if sig is None:
                continue
            rows.append({"coin": coin, "close": m["close"], "tau": tau, "spot": cl[i],
                         "strike": m["strike"], "sigma": sig, "y": 1 if m["yes"] else 0,
                         "hist": cl[max(0, i - 90):i + 1]})
    return rows


def clip(p, e=1e-4):
    return min(max(p, e), 1 - e)


def metrics(ps, ys):
    n = len(ys)
    if n == 0:
        return {"n": 0, "brier": float("nan"), "logloss": float("nan")}
    b = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
    ll = -sum(math.log(clip(p)) if y else math.log(1 - clip(p)) for p, y in zip(ps, ys)) / n
    return {"n": n, "brier": b, "logloss": ll}


def split(rows):
    closes = sorted({r["close"] for r in rows})
    cut = closes[int(len(closes) * 0.7)]
    return [r for r in rows if r["close"] < cut], [r for r in rows if r["close"] >= cut]


def model_fn(vol_mult=1.15, basis_bps=2.0, **kw):
    def f(r):
        return prob_yes(r["spot"], r["strike"], r["tau"], r["sigma"] * vol_mult, None, basis_bps, **kw)
    return f


def report(name, rows, fn, detail=True):
    ps = [fn(r) for r in rows]
    ys = [r["y"] for r in rows]
    tot = metrics(ps, ys)
    print(f"\n== {name}: n={tot['n']} Brier={tot['brier']:.4f} LogLoss={tot['logloss']:.4f}")
    if not detail:
        return tot
    for tau in TAUS:
        idx = [i for i, r in enumerate(rows) if r["tau"] == tau]
        m = metrics([ps[i] for i in idx], [ys[i] for i in idx])
        print(f"   tau={tau:>3}s  n={m['n']:>5} Brier={m['brier']:.4f} LL={m['logloss']:.4f}")
    for coin in COINS:
        idx = [i for i, r in enumerate(rows) if r["coin"] == coin]
        if idx:
            m = metrics([ps[i] for i in idx], [ys[i] for i in idx])
            print(f"   {coin:<4} n={m['n']:>5} Brier={m['brier']:.4f} LL={m['logloss']:.4f}")
    bins = [0, .05, .15, .3, .5, .7, .85, .95, 1.0001]
    print("   calibration (pred bin: n, mean pred, actual UP rate)")
    for lo, hi in zip(bins, bins[1:]):
        idx = [i for i, p in enumerate(ps) if lo <= p < hi]
        if idx:
            print(f"     [{lo:.2f},{min(hi, 1):.2f}) n={len(idx):>5} pred={sum(ps[i] for i in idx)/len(idx):.3f} "
                  f"actual={sum(ys[i] for i in idx)/len(idx):.3f}")
    return tot


def load(days, coins):
    rows = []
    for c in coins:
        rows += build_samples(c, days)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--coins", default="BTC,ETH,SOL,XRP")
    a = ap.parse_args()
    rows = load(a.days, a.coins.split(","))
    train, held = split(rows)
    print(f"samples: train={len(train)} held-out={len(held)}")
    report("baseline (held-out)", held, model_fn())
    report("baseline (train)", train, model_fn(), detail=False)
    report("student-t df=4 (held-out)", held, model_fn(tail_df=4))
