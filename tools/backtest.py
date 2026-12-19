"""Backtest the fair-value model on historical settled Kalshi 15-minute markets.

Public, unauthenticated data only:
  * Kalshi settled markets (floor_strike, close_time, result) and 1-minute market candlesticks
    (the market's own yes bid/ask, our benchmark to beat).
  * Coinbase 1-minute candles: the spot proxy and the volatility estimate, as in no-key mode.

For every market the model is evaluated at several times to close using only candles that had
finished by then (no lookahead). Markets are split chronologically: the oldest 70% are the
training split (tune there only), the newest 30% are held out and give the reported numbers.

Responses are cached under tools/cache/ (git-ignored). Run from the repo root:

    C:\\venvs\\kalshi\\Scripts\\python -m tools.backtest --days 10
    C:\\venvs\\kalshi\\Scripts\\python -m tools.backtest --days 10 --variant v1.4.2
    C:\\venvs\\kalshi\\Scripts\\python -m tools.backtest --days 10 --grid      # tunes on training only

Limitations: the live bot also maxes the candle volatility with 5-second realized volatility and
can stream the settlement index itself; neither has public history, so this scores the
Coinbase-candle model (no-key mode) at minute boundaries.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kalshi_bot import learner  # noqa: E402
from kalshi_bot.config import DEFAULT_SERIES, Config  # noqa: E402
from kalshi_bot.ledger import gap_mean  # noqa: E402
from kalshi_bot.model import horizon_vol_scale, market_blend, prob_yes, reversion_spot  # noqa: E402
from kalshi_bot.spot import blended_sigma  # noqa: E402

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
CB = "https://api.exchange.coinbase.com"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
TAUS = (600, 300, 120, 60)
TRAIN_FRAC = 0.70
EPS = 1e-4
SEC_PER_YEAR = 365 * 86400

_session = requests.Session()


# ------------------------------------------------------------------ fetching (cached, polite)
def _get(url: str, params: dict, cache_key: str | None, sleep: float = 0.2):
    path = os.path.join(CACHE, cache_key + ".json") if cache_key else None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(5):
        time.sleep(sleep * (1 + 4 * attempt))
        try:
            r = _session.get(url, params=params, timeout=20)
            if r.status_code == 429:
                continue
            r.raise_for_status()
            data = r.json()
            break
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
    else:
        raise RuntimeError(f"rate limited: {url}")
    if path:
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    return data


def iso_ts(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def settled_markets(series: str, start_ts: int, end_ts: int) -> list[dict]:
    out, cursor, page = [], None, 0
    while True:
        params = {"series_ticker": series, "status": "settled", "limit": 200,
                  "min_close_ts": start_ts, "max_close_ts": end_ts}
        if cursor:
            params["cursor"] = cursor
        data = _get(f"{KALSHI}/markets", params, f"mk_{series}_{start_ts}_{end_ts}_{page}")
        for m in data.get("markets", []):
            if m.get("result") in ("yes", "no") and m.get("floor_strike") is not None:
                out.append({"series": series, "ticker": m["ticker"], "strike": float(m["floor_strike"]),
                            "open_ts": iso_ts(m["open_time"]), "close_ts": iso_ts(m["close_time"]),
                            "y": 1 if m["result"] == "yes" else 0,
                            "settle": float(m["expiration_value"]) if m.get("expiration_value") else None})
        cursor, page = data.get("cursor"), page + 1
        if not cursor or not data.get("markets"):
            break
    return sorted(out, key=lambda m: m["close_ts"])


def coinbase_closes(product: str, start_ts: int, end_ts: int, kind: str = "close") -> dict[int, float]:
    """{minute start ts: close} (kind="avg": (open+high+low+close)/4, a proxy for the minute's
    average price; kind="high"/"low": the candle's high/low). Chunks of 300 minutes aligned to the clock so the cache is reusable."""
    chunk = 300 * 60
    closes: dict[int, float] = {}
    now = time.time()
    t = start_ts - start_ts % chunk
    while t < end_ts:
        a, b = t, t + chunk - 60
        key = f"cb_{product}_{a}" if b + 3600 < now else None   # only cache finished chunks
        rows = _get(f"{CB}/products/{product}/candles",
                    {"granularity": 60, "start": datetime.fromtimestamp(a, timezone.utc).isoformat(),
                     "end": datetime.fromtimestamp(b, timezone.utc).isoformat()}, key)
        for c in rows:   # [time, low, high, open, close, volume]
            col = {"close": 4, "high": 2, "low": 1}.get(kind)
            closes[int(c[0])] = float(c[col]) if col is not None else sum(map(float, c[1:5])) / 4
        t += chunk
    return closes


def kalshi_quotes(markets: list[dict], batch: int = 20) -> dict[str, dict[int, tuple[float, float]]]:
    """{ticker: {candle end ts: (yes bid close, yes ask close)}} from 1-minute market candlesticks."""
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for i in range(0, len(markets), batch):
        grp = markets[i:i + batch]
        params = {"market_tickers": ",".join(m["ticker"] for m in grp),
                  "start_ts": min(m["open_ts"] for m in grp), "end_ts": max(m["close_ts"] for m in grp),
                  "period_interval": 1}
        data = _get(f"{KALSHI}/markets/candlesticks", params, f"kq_{grp[0]['ticker']}_{len(grp)}", sleep=0.1)
        for mk in data.get("markets", []):
            q = {}
            for c in mk.get("candlesticks", []):
                try:
                    q[int(c["end_period_ts"])] = (float(c["yes_bid"]["close_dollars"]),
                                                  float(c["yes_ask"]["close_dollars"]))
                except (KeyError, TypeError, ValueError):
                    pass
            out[mk.get("market_ticker") or mk.get("ticker")] = q
    return out


# ------------------------------------------------------------------ dataset
@dataclass
class Series1m:
    """Dense 1-minute closes (gaps carried forward). closes[i] is the close of minute t0 + 60*i."""
    t0: int
    closes: list[float]
    gaps_ts: list[int] = field(default_factory=list)      # settlement times (sorted) ...
    gaps_cum: list[float] = field(default_factory=lambda: [0.0])  # ... and prefix sums of feed gap bps
    _ew: dict = field(default_factory=dict, repr=False)            # cache of exponentially weighted means
    highs: list[float] | None = None      # candle high/low aligned with closes (a missing minute: its close)
    lows: list[float] | None = None

    def set_ranges(self, highs: dict[int, float], lows: dict[int, float]) -> None:
        ts = [self.t0 + 60 * i for i in range(len(self.closes))]
        self.highs = [highs.get(t, c) for t, c in zip(ts, self.closes)]
        self.lows = [lows.get(t, c) for t, c in zip(ts, self.closes)]

    def set_gaps(self, gaps: list[tuple[int, float]]) -> None:
        """Feed-vs-settlement gaps (close ts, bps) for the learned-basis model, as the bot records them."""
        gaps = sorted(gaps)
        self.gaps_ts = [t for t, _ in gaps]
        self.gaps_cum = [0.0]
        self._ew = {}
        for _, g in gaps:
            self.gaps_cum.append(self.gaps_cum[-1] + g)

    def learned_bias(self, ts: int, window: int, prior_n: float, delay: int = 60,
                     halflife: float = 0.0) -> float:
        """The bot's learned feed bias at `ts`: shrunk mean of the last `window` gaps known by then
        (a round's gap counts only `delay` seconds after it closed). halflife > 0: exponentially
        weighted mean, exactly as ledger.basis_stats computes it."""
        k = bisect.bisect_right(self.gaps_ts, ts - delay)
        n = min(k, window)
        if n == 0:
            return 0.0
        if halflife > 0:
            key = (k, n, halflife)
            mean = self._ew.get(key)
            if mean is None:
                gaps = [self.gaps_cum[j + 1] - self.gaps_cum[j] for j in range(k - 1, k - n - 1, -1)]
                mean = self._ew[key] = gap_mean(gaps, halflife)
        else:
            mean = (self.gaps_cum[k] - self.gaps_cum[k - n]) / n
        return n / (n + prior_n) * mean

    @classmethod
    def build(cls, raw: dict[int, float]) -> "Series1m":
        keys = sorted(raw)
        t0, t1 = keys[0], keys[-1]
        out, last = [], raw[t0]
        for t in range(t0, t1 + 60, 60):
            last = raw.get(t, last)
            out.append(last)
        return cls(t0, out)

    def upto(self, ts: int) -> int:
        """Index of the last minute candle that had finished at `ts` (start <= ts - 60), or -1."""
        return (ts - 60 - self.t0) // 60 if ts - 60 >= self.t0 else -1


@dataclass
class Row:
    series: str
    ticker: str
    close_ts: int
    tau: int
    strike: float
    spot: float
    idx: int              # index into the coin's Series1m (last finished candle)
    y: int
    mid: float | None     # Kalshi mid at the same moment, if the book was two-sided


def build_rows(markets: list[dict], bars: dict[str, Series1m], quotes: dict) -> list[Row]:
    rows = []
    for m in markets:
        s = bars[m["series"]]
        for tau in TAUS:
            t = m["close_ts"] - tau
            i = s.upto(t)
            if i < 100 or i >= len(s.closes):
                continue
            mid = None
            bq = quotes.get(m["ticker"], {}).get(t)
            if bq and 0 < bq[0] < bq[1] < 1:
                mid = (bq[0] + bq[1]) / 2
            rows.append(Row(m["series"], m["ticker"], m["close_ts"], tau, m["strike"], s.closes[i], i, m["y"], mid))
    return rows


def load(days: int, end_ts: int | None = None, coins: list[str] | None = None, with_quotes: bool = True):
    end_ts = end_ts or int(time.time()) // 86400 * 86400          # midnight UTC: reproducible cache keys
    start_ts = end_ts - days * 86400
    markets, bars, quotes = [], {}, {}
    for series, product in DEFAULT_SERIES.items():
        if coins and not any(c.upper() in series for c in coins):
            continue
        ms = settled_markets(series, start_ts, end_ts)
        print(f"{series}: {len(ms)} settled markets", file=sys.stderr)
        bars[series] = s = Series1m.build(coinbase_closes(product, start_ts - 2 * 86400, end_ts))
        avgs = Series1m.build(coinbase_closes(product, start_ts - 2 * 86400, end_ts, "avg"))
        s.set_ranges(coinbase_closes(product, start_ts - 2 * 86400, end_ts, "high"),
                     coinbase_closes(product, start_ts - 2 * 86400, end_ts, "low"))
        s.set_gaps(feed_gaps(ms, avgs))
        if with_quotes:
            quotes.update(kalshi_quotes(ms))
        markets += ms
    return build_rows(markets, bars, quotes), bars


def feed_gaps(markets: list[dict], avgs: Series1m) -> list[tuple[int, float]]:
    """(close ts, bps) of our feed's final-minute average vs. the official settlement value, the
    quantity the bot's no-key mode learns (ledger.record_basis). Coinbase OHLC/4 of the final
    minute stands in for the average of the live ticks."""
    out = []
    for m in markets:
        i = avgs.upto(m["close_ts"])
        if m["settle"] and 0 <= i < len(avgs.closes):
            out.append((m["close_ts"], (avgs.closes[i] - m["settle"]) / m["settle"] * 1e4))
    return out


def split(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    closes = sorted({r.close_ts for r in rows})
    cut = closes[int(len(closes) * TRAIN_FRAC)]
    return [r for r in rows if r.close_ts < cut], [r for r in rows if r.close_ts >= cut]


# ------------------------------------------------------------------ model under test
@dataclass
class Params:
    ewma_lambda: float = 0.94
    lookback_min: int = 90
    floor_annual: float = 0.20
    vol_multiplier: float = Config.vol_multiplier
    basis_bps: float = Config.basis_bps
    tail_df: float = Config.tail_df   # >2: Student-t tails with this many degrees of freedom; 0 = normal
    vol_multiplier_short: float = Config.vol_multiplier_short
    vol_long_weight: float = Config.vol_long_weight
    vol_long_min: int = Config.vol_long_min
    vol_range_weight: float = Config.vol_range_weight   # share of candle-range (Parkinson) variance
    learn_basis: bool = Config.learn_basis      # remove the learned Coinbase-vs-index gap (no-key mode)
    basis_window: int = Config.basis_window
    basis_halflife: float = Config.basis_halflife
    basis_prior_n: float = Config.basis_prior_n
    market_blend_model: float = Config.market_blend_model   # static market blend (two-sided book only)
    market_blend_mid: float = Config.market_blend_mid
    blend_reversion: float = Config.blend_reversion     # mean-reversion drift fed into the blend (quoted rows only)
    blend_reversion_min: int = Config.blend_reversion_min
    extra: dict = field(default_factory=dict)


def sigma_at(s: Series1m, i: int, p: Params) -> float:
    floor = p.floor_annual / math.sqrt(SEC_PER_YEAR)
    n = max(p.lookback_min, p.vol_long_min + 1 if p.vol_long_weight > 0 else 0)
    lo = max(0, i - n + 1)
    hl = p.vol_range_weight > 0 and s.highs is not None
    sig = blended_sigma(s.closes[lo: i + 1], p.ewma_lambda, floor, p.lookback_min,
                        p.vol_long_weight, p.vol_long_min,
                        highs=s.highs[lo: i + 1] if hl else None, lows=s.lows[lo: i + 1] if hl else None,
                        range_weight=p.vol_range_weight)
    return sig if sig is not None else floor * 2.5


def predict(r: Row, bars: dict[str, Series1m], p: Params) -> float:
    s = bars[r.series]
    sigma = sigma_at(s, r.idx, p) * p.vol_multiplier * horizon_vol_scale(r.tau, p.vol_multiplier_short)
    spot = r.spot
    if p.learn_basis:
        spot /= 1 + s.learned_bias(r.close_ts - r.tau, p.basis_window, p.basis_prior_n,
                                       halflife=p.basis_halflife) * 1e-4
    L = p.blend_reversion_min
    if p.blend_reversion and r.mid is not None and r.idx >= L:   # as the bot: only where the blend applies
        past = s.closes[r.idx - L] * spot / r.spot               # same feed-gap correction as spot
        spot = reversion_spot(spot, past, 60.0 * L, p.blend_reversion, float(r.tau))
    return prob_yes(spot, r.strike, float(r.tau), sigma, None, p.basis_bps, tail_df=p.tail_df)


# ------------------------------------------------------------------ scoring
def brier(ps, ys) -> float:
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps) if ps else float("nan")


def logloss(ps, ys) -> float:
    if not ps:
        return float("nan")
    tot = 0.0
    for p, y in zip(ps, ys):
        p = min(max(p, EPS), 1 - EPS)
        tot -= math.log(p if y else 1 - p)
    return tot / len(ps)


def calibration(ps, ys, bins: int = 10) -> list[tuple[str, int, float, float]]:
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(p, y) for p, y in zip(ps, ys) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if sel:
            out.append((f"{lo:.1f}-{hi:.1f}", len(sel), sum(p for p, _ in sel) / len(sel),
                        sum(y for _, y in sel) / len(sel)))
    return out


def ece(ps, ys, bins: int = 10) -> float:
    """Expected calibration error: size-weighted |mean predicted - actual rate| across bins."""
    n = len(ps)
    return sum(k * abs(mp - ay) for _, k, mp, ay in calibration(ps, ys, bins)) / n if n else float("nan")


def score(rows: list[Row], ps: list[float]) -> dict:
    ys = [r.y for r in rows]
    res = {"n": len(rows), "brier": brier(ps, ys), "logloss": logloss(ps, ys), "ece": ece(ps, ys),
           "by_tau": {}, "by_coin": {}}
    for tau in TAUS:
        sel = [k for k, r in enumerate(rows) if r.tau == tau]
        sp, sy = [ps[k] for k in sel], [ys[k] for k in sel]
        res["by_tau"][tau] = {"n": len(sel), "brier": brier(sp, sy), "logloss": logloss(sp, sy), "ece": ece(sp, sy)}
    for coin in sorted({r.series for r in rows}):
        sel = [k for k, r in enumerate(rows) if r.series == coin]
        sp, sy = [ps[k] for k in sel], [ys[k] for k in sel]
        res["by_coin"][coin] = {"n": len(sel), "brier": brier(sp, sy), "logloss": logloss(sp, sy)}
    res["calibration"] = calibration(ps, ys)
    return res


def blended(r: Row, raw: float, p: Params) -> float:
    """What the bot uses when the self-learner is not active: the static market blend (if on)."""
    if r.mid is None:
        return raw
    return market_blend(raw, r.mid, r.mid, p.market_blend_model, p.market_blend_mid)


def evaluate(rows: list[Row], bars: dict, p: Params) -> dict:
    return score(rows, [blended(r, predict(r, bars, p), p) for r in rows])


def fit_blend(rows: list[Row], raw: list[float], iters: int = 50) -> tuple[float, float]:
    """Least-log-loss static market blend (w_model, w_mid) on the quoted rows, in the exact form
    of model.market_blend (no intercept, same logit clipping). Newton steps, numpy."""
    import numpy as np
    pick = [(k, r) for k, r in enumerate(rows) if r.mid is not None]
    if not pick:
        return 1.0, 0.0

    def lg(x: float, lo: float) -> float:
        x = min(max(x, lo), 1 - lo)
        return math.log(x / (1 - x))

    X = np.array([[lg(raw[k], 1e-4), lg(r.mid, 0.01)] for k, r in pick])
    y = np.array([r.y for _, r in pick], dtype=float)
    th = np.array([0.5, 0.5])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ th)))
        g = X.T @ (p - y)
        h = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        th = th - step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(th[0]), float(th[1])


# ------------------------------------------------------------------ self-learner, walk-forward
def _fit_np(x1, x2, y, w, start, ridge, prior=learner.PRIOR):
    """learner.fit, vectorised with numpy (same Newton steps, ridge and bounds)."""
    import numpy as np
    prior = np.array(prior)
    th = np.array(start, dtype=float)
    X = np.stack([np.ones_like(x1), x1, x2], axis=1)
    for _ in range(25):
        z = X @ th
        p = 1.0 / (1.0 + np.exp(-z))
        g = ridge * (th - prior) + X.T @ (w * (p - y))
        h = ridge * np.eye(3) + (X * (w * p * (1 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            break
        th = th - step
        if np.max(np.abs(step)) < 1e-7:
            break
    return tuple(float(min(max(th[i], learner.BOUNDS[i][0]), learner.BOUNDS[i][1])) for i in range(3))


def simulate_learner(rows: list[Row], raw: list[float], always_on: bool = False,
                     half_life_s: float = learner.HALF_LIFE_S, ridge: float = learner.RIDGE,
                     min_rounds: int = learner.MIN_ROUNDS, evidence_rounds: int = learner.EVIDENCE_ROUNDS,
                     max_points: int = learner.MAX_POINTS, fallback=None,
                     prior: tuple = learner.PRIOR, judge_vs_fallback: bool = False) -> tuple[list[float], dict]:
    """Replay the v1.5.0 self-learner (learner.py) over `rows` in time order, without lookahead.

    As live: every round is first scored with the correction as it stood before its result was known,
    then its quoted estimates become training points; the correction is refitted after every 15-minute
    window and is USED only while it beats the raw model on the latest `evidence_rounds` rounds with 95%
    confidence (clustered by window). Rows without a two-sided quote keep the raw probability; while the
    correction is not used, quoted rows get `fallback(row, raw)` (the static market blend) if given.
    `prior` is where the correction starts and what its ridge pulls towards; with `judge_vs_fallback`
    it must beat the fallback (not the raw model) to be used, as learner.py does since 2026-12-14 19:00.
    Returns (probabilities the bot would have used, summary)."""
    import numpy as np
    by_win: dict[int, list[int]] = {}
    for k, r in enumerate(rows):
        by_win.setdefault(r.close_ts, []).append(k)
    out = list(raw)
    params, active = tuple(prior), False
    pts: list[tuple] = []                                  # (close_ts, x1, x2, y, weight)
    ev: list[tuple[int, float]] = []                       # (close_ts, learned - raw) per round
    on_rows = 0
    for w in sorted(by_win):
        tickers: dict[str, list[int]] = {}
        for k in by_win[w]:
            tickers.setdefault(rows[k].ticker, []).append(k)
        for ks in tickers.values():
            q = [k for k in ks if rows[k].mid is not None]
            if always_on or active:
                for k in q:
                    out[k] = learner.apply(params, raw[k], rows[k].mid)
                on_rows += len(q)
            elif fallback:
                for k in q:
                    out[k] = fallback(rows[k], raw[k])
            if not q:
                continue
            y = rows[q[0]].y
            base = [fallback(rows[k], raw[k]) if (fallback and judge_vs_fallback) else raw[k] for k in q]
            d = sum((learner.apply(params, raw[k], rows[k].mid) - y) ** 2 - (b - y) ** 2
                    for k, b in zip(q, base)) / len(q)
            ev.append((w, d))
            for k in q:
                _, x1, x2 = learner.features(raw[k], rows[k].mid)
                pts.append((w, x1, x2, y, 1.0 / len(q)))
        if not pts:
            continue
        recent = pts[-max_points:]
        a = np.array(recent)
        decay = 0.5 ** ((w - a[:, 0]) / half_life_s)
        params = _fit_np(a[:, 1], a[:, 2], a[:, 3], a[:, 4] * decay, params, ridge, prior)
        diff, se = learner._clustered(ev[-evidence_rounds:])
        active = (len(ev[-evidence_rounds:]) >= min_rounds and diff is not None and se is not None
                  and diff + 1.96 * se < 0)
    return out, {"params": params, "active_at_end": active, "rows_adjusted": on_rows}


def report(name: str, res: dict, market: dict | None = None) -> str:
    lines = [f"== {name}: n={res['n']}  Brier {res['brier']:.5f}  log loss {res['logloss']:.5f}  ECE {res['ece']:.4f}"]
    for tau, b in res["by_tau"].items():
        mk = ""
        if market:
            m = market["by_tau"][tau]
            mk = f"   | market Brier {m['brier']:.5f} LL {m['logloss']:.5f} (n={m['n']})"
        lines.append(f"   {tau:>4}s left: n={b['n']:<5} Brier {b['brier']:.5f}  LL {b['logloss']:.5f}  ECE {b['ece']:.4f}{mk}")
    for coin, b in res["by_coin"].items():
        lines.append(f"   {coin:<9} n={b['n']:<5} Brier {b['brier']:.5f}  LL {b['logloss']:.5f}")
    lines.append("   calibration (bin, n, mean predicted, actual UP rate):")
    for lab, k, mp, ay in res["calibration"]:
        lines.append(f"     {lab}  {k:>5}  {mp:.3f}  {ay:.3f}")
    return "\n".join(lines)


VARIANTS = {
    "current": Params(),                                    # follows Config defaults
    "nobasis": Params(learn_basis=False),                   # harness before 2026-12-14 14:00 (no learned gap)
    "v1.4.2": Params(vol_multiplier=1.15, tail_df=0.0),     # model before the 2026-12-14 change
    "normal": Params(tail_df=0.0),                          # current volatility, normal tails
    "noshort": Params(vol_multiplier_short=1.0),          # before 2026-12-14 17:00 (no near-close vol scale)
    "longvol": Params(vol_long_weight=0.3, vol_long_min=240),  # 2026-12-14 13:00 test (not adopted)
    "noblend": Params(market_blend_model=1.0, market_blend_mid=0.0),   # before 2026-12-14 18:00 (no market blend)
    "blend": Params(market_blend_model=0.22, market_blend_mid=0.79),   # 2026-12-14 18:00 fit (training split)
    "gaphl10": Params(basis_halflife=10.0),               # 2026-12-14 23:00 test: faster feed gap (not adopted)
    "range50": Params(vol_range_weight=0.5),              # 2026-12-16 23:00 test: half candle-range vol (not adopted)
    "norev": Params(blend_reversion=0.0),                 # before 2026-12-19 11:00 (no reversion in the blend)
    "rev50": Params(blend_reversion=-0.5),                # 2026-12-19 11:00 test: 15-min mean reversion in the blend
}


def grid(train: list[Row], bars: dict, base: Params, field_name: str, values) -> list[tuple[float, float, float]]:
    out = []
    for v in values:
        r = evaluate(train, bars, replace(base, **{field_name: v}))
        out.append((v, r["brier"], r["logloss"]))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--end", help="last day of data, YYYY-MM-DD (UTC midnight; default: now) - pin it to compare runs")
    ap.add_argument("--coins", nargs="*")
    ap.add_argument("--variant", default="current", choices=sorted(VARIANTS))
    ap.add_argument("--no-quotes", action="store_true", help="skip Kalshi market prices")
    ap.add_argument("--learner", action="store_true",
                    help="also replay the self-learner walk-forward (falls back to the variant's blend)")
    ap.add_argument("--grid", action="store_true", help="tune tail_df / vol_multiplier on the training split")
    ap.add_argument("--compare", nargs="*", choices=sorted(VARIANTS),
                    help="with --since: score these variants side by side (default: --variant)")
    ap.add_argument("--refit-blend", nargs="*", choices=sorted(VARIANTS), metavar="VARIANT",
                    help="refit the static market blend on the training split for each variant, then score "
                         "the held-out split with those weights (default: --variant)")
    ap.add_argument("--zfeature", action="store_true",
                    help="fit the blend with a third term, the past-L-minute return in sigma units (train only), "
                         "and score held-out and forward (--since) against the 2-term blend")
    ap.add_argument("--since", help="forward test: score only rounds closing on/after YYYY-MM-DD (UTC), all of them "
                                    "out-of-sample (use when every parameter was fitted on data before that date)")
    a = ap.parse_args(argv)

    end_ts = iso_ts(a.end + "T00:00:00Z") if a.end else None
    rows, bars = load(a.days, end_ts=end_ts, coins=a.coins, with_quotes=not a.no_quotes)
    if a.zfeature:
        zfeature_report(rows, bars, VARIANTS[a.variant], iso_ts(a.since + "T00:00:00Z") if a.since else None)
        return
    if a.since:
        fresh = forward_rows(rows, iso_ts(a.since + "T00:00:00Z"))
        print(f"rows: {len(rows)}  forward (closing on/after {a.since}): {len(fresh)}")
        for name in a.compare or [a.variant]:
            print(report_with_market(f"{name} model, forward", fresh, bars, VARIANTS[name]))
        return
    train, test = split(rows)
    print(f"rows: {len(rows)}  train {len(train)}  held-out {len(test)}")
    if a.refit_blend is not None:
        for name in a.refit_blend or [a.variant]:
            p0 = VARIANTS[name]
            wm, wx = fit_blend(train, [predict(r, bars, p0) for r in train])
            p1 = replace(p0, market_blend_model=round(wm, 3), market_blend_mid=round(wx, 3))
            print(f"{name}: blend refit on training  w_model {wm:.4f}  w_mid {wx:.4f} "
                  f"(was {p0.market_blend_model} / {p0.market_blend_mid})")
            print(report_with_market(f"{name} + refit blend, held-out", test, bars, p1))
        return
    if a.grid:
        base = VARIANTS[a.variant]
        for name, vals in (("tail_df", (0.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0)),
                           ("vol_multiplier", (0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3)),
                           ("vol_multiplier_short", (0.75, 0.8, 0.85, 0.9, 0.95, 1.0)),
                           ("basis_window", (10, 25, 50, 100, 200, 400, 800)),
                           ("basis_prior_n", (0.0, 5.0, 10.0, 25.0, 50.0)),
                           ("basis_halflife", (0.0, 10.0, 25.0, 50.0, 100.0)),
                           ("vol_range_weight", (0.0, 0.25, 0.5, 0.75, 1.0)),
                           ("blend_reversion", (0.0, -0.25, -0.5, -0.75, -1.0))):
            for v, b, ll in grid(train, bars, base, name, vals):
                print(f"train {name}={v:<5}  Brier {b:.5f}  LL {ll:.5f}")
        return
    p = VARIANTS[a.variant]
    if a.learner:
        allr = sorted(rows, key=lambda r: (r.close_ts, r.series, -r.tau))
        raw = [predict(r, bars, p) for r in allr]
        cut = test[0].close_ts if test else 0
        ix = [k for k, r in enumerate(allr) if r.close_ts >= cut]
        fb = lambda r, x: blended(r, x, p)
        print(report(f"{a.variant} without the self-learner, held-out",
                     score([allr[k] for k in ix], [fb(allr[k], raw[k]) for k in ix])))
        blend_prior = (0.0, p.market_blend_model, p.market_blend_mid)
        runs = (("v1.5 learner: prior raw, judged vs raw, gated", learner.PRIOR, False, False),
                ("learner: prior blend, judged vs blend, gated (learner_prior_blend)", blend_prior, True, False),
                ("learner always on, prior raw", learner.PRIOR, False, True),
                ("learner always on, prior blend", blend_prior, True, True))
        for tag, prior, judge, always in runs:
            ps, info = simulate_learner(allr, raw, always_on=always, fallback=fb, prior=prior, judge_vs_fallback=judge)
            print(report(f"{a.variant} + {tag}, held-out", score([allr[k] for k in ix], [ps[k] for k in ix])))
            print(f"   learner: {info}")
        return
    for name, part in (("train", train), ("held-out", test)):
        print(report_with_market(f"{a.variant} model, {name}", part, bars, p))


def _lg(x: float, lo: float) -> float:
    x = min(max(x, lo), 1 - lo)
    return math.log(x / (1 - x))


def z_value(r: Row, bars: dict, p: Params, L: int = 15) -> float:
    """Past-L-minute log return in units of its own expected std dev (sigma * sqrt(60 L))."""
    s = bars[r.series]
    if r.idx < L:
        return 0.0
    sig = sigma_at(s, r.idx, p) * p.vol_multiplier
    return math.log(s.closes[r.idx] / s.closes[r.idx - L]) / (sig * math.sqrt(60.0 * L))


def fit_blend_z(rows: list[Row], raw: list[float], zs: list[float], iters: int = 50) -> tuple[float, float, float]:
    """Least-log-loss blend  sigmoid(a*logit(raw) + b*logit(mid) + c*z)  on the quoted rows."""
    import numpy as np
    pick = [k for k, r in enumerate(rows) if r.mid is not None]
    X = np.array([[_lg(raw[k], 1e-4), _lg(rows[k].mid, 0.01), zs[k]] for k in pick])
    y = np.array([rows[k].y for k in pick], dtype=float)
    th = np.array([0.5, 0.5, 0.0])
    for _ in range(iters):
        q = 1.0 / (1.0 + np.exp(-(X @ th)))
        g = X.T @ (q - y)
        h = (X * (q * (1 - q))[:, None]).T @ X + 1e-9 * np.eye(3)
        step = np.linalg.solve(h, g)
        th = th - step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(th[0]), float(th[1]), float(th[2])


def zfeature_report(rows: list[Row], bars: dict, p: Params, since_ts: int | None) -> None:
    train, test = split(rows)
    p0 = replace(p, blend_reversion=0.0)
    ptr = [predict(r, bars, p0) for r in train]
    a, b, c = fit_blend_z(train, ptr, [z_value(r, bars, p0) for r in train])
    print(f"3-term blend fitted on training: w_model {a:.4f}  w_mid {b:.4f}  w_z {c:.4f}")

    def run(part: list[Row], tag: str) -> None:
        raw = [predict(r, bars, p0) for r in part]
        base = [blended(r, x, p0) for r, x in zip(part, raw)]
        new = []
        for r, x in zip(part, raw):
            if r.mid is None:
                new.append(x)
            else:
                z = a * _lg(x, 1e-4) + b * _lg(r.mid, 0.01) + c * z_value(r, bars, p0)
                new.append(min(max(1.0 / (1.0 + math.exp(-z)), 0.001), 0.999))
        print(report(f"2-term blend (current), {tag}", score(part, base)))
        print(report(f"3-term blend with z, {tag}", score(part, new)))

    run(test, "held-out")
    if since_ts is not None:
        run(forward_rows(rows, since_ts), "forward")


def forward_rows(rows: list[Row], since_ts: int) -> list[Row]:
    """Rows of rounds closing at or after `since_ts`. Earlier rounds still feed the learned feed gap
    (Series1m keeps the whole history), so the forward rows see the same state the live bot would."""
    return [r for r in rows if r.close_ts >= since_ts]


def report_with_market(name: str, part: list[Row], bars: dict, p: Params) -> str:
    res = evaluate(part, bars, p)
    quoted = [r for r in part if r.mid is not None]
    mres = score(quoted, [r.mid for r in quoted]) if quoted else None
    out = report(name, res, mres)
    if mres:
        same = evaluate(quoted, bars, p)
        out += (f"\n   on the {len(quoted)} rows with a market quote: model Brier {same['brier']:.5f} "
                f"LL {same['logloss']:.5f}  vs market Brier {mres['brier']:.5f} LL {mres['logloss']:.5f}")
    return out


if __name__ == "__main__":
    main()
