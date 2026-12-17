"""Volatility estimate from Coinbase 1-minute candles (public REST, no key).

Refreshed once a minute in a worker thread; not on the latency-critical path.
"""
from __future__ import annotations

import math

import requests

CB = "https://api.exchange.coinbase.com"


PARKINSON_K = 1.0 / (4.0 * math.log(2.0))


def minute_variances(closes, highs=None, lows=None, range_weight: float = 0.0) -> list[float]:
    """One variance estimate per 1-minute return (oldest first).

    range_weight = 0: squared close-to-close log returns. range_weight > 0 (needs highs/lows aligned
    with closes): mix in the Parkinson estimate ln(high/low)^2 / (4 ln 2) of the minute the return
    ends in, (1 - w) * r^2 + w * parkinson. The candle's range uses every trade in the minute, so it
    is a far less noisy estimate of that minute's variance than one squared return.
    """
    use_range = range_weight > 0 and highs is not None and lows is not None
    out = []
    for k, (a, b) in enumerate(zip(closes, closes[1:])):
        if a <= 0 or b <= 0:
            continue
        v = math.log(b / a) ** 2
        if use_range:
            h, lo = highs[k + 1], lows[k + 1]
            if h > 0 and lo > 0 and h >= lo:
                v = (1.0 - range_weight) * v + range_weight * PARKINSON_K * math.log(h / lo) ** 2
        out.append(v)
    return out


def ewma_sigma(closes, ewma_lambda: float = 0.94, floor: float = 0.0,
               highs=None, lows=None, range_weight: float = 0.0) -> float | None:
    """Per-second EWMA volatility from consecutive 1-minute closes (oldest first), optionally
    mixing in each candle's high/low range (see minute_variances).

    None with fewer than 10 returns. Shared by the live bot and tools/backtest.py.
    """
    vs = minute_variances(closes, highs, lows, range_weight)
    if len(vs) < 10:
        return None
    var = sum(vs[:10]) / 10.0  # seed
    for v in vs[10:]:
        var = ewma_lambda * var + (1 - ewma_lambda) * v
    return max(math.sqrt(var / 60.0), floor)


def long_run_sigma(closes) -> float | None:
    """Per-second volatility from the plain mean of squared 1-minute log returns (oldest first)."""
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(rets) < 10:
        return None
    return math.sqrt(sum(x * x for x in rets) / len(rets) / 60.0)


def blended_sigma(closes, ewma_lambda: float = 0.94, floor: float = 0.0, lookback_min: int = 90,
                  long_weight: float = 0.0, long_min: int = 240,
                  highs=None, lows=None, range_weight: float = 0.0) -> float | None:
    """EWMA volatility over the last `lookback_min` closes, optionally blended in variance with the
    long-run volatility over the last `long_min` closes:
        var = (1 - long_weight) * ewma^2 + long_weight * long_run^2
    long_weight = 0 gives plain EWMA. highs/lows (aligned with closes) and range_weight > 0 mix the
    candle ranges into the EWMA (see minute_variances). Shared by the live bot and tools/backtest.py.
    """
    closes = list(closes)
    if range_weight > 0 and highs is not None and lows is not None:
        highs, lows = list(highs)[-lookback_min:], list(lows)[-lookback_min:]
    else:
        highs = lows = None
    ew = ewma_sigma(closes[-lookback_min:], ewma_lambda, 0.0, highs, lows, range_weight)
    if ew is None:
        return None
    if long_weight > 0:
        lr = long_run_sigma(closes[-(long_min + 1):])
        if lr is not None:
            ew = math.sqrt((1.0 - long_weight) * ew * ew + long_weight * lr * lr)
    return max(ew, floor)


class VolEstimator:
    def __init__(self, product: str, lookback_min: int = 90, ewma_lambda: float = 0.94,
                 floor_annual: float = 0.20, timeout: float = 4.0,
                 long_weight: float = 0.0, long_min: int = 240, range_weight: float = 0.0):
        self.product = product
        self.lookback_min = lookback_min
        self.ewma_lambda = ewma_lambda
        # floor in per-second units (crypto trades 24/7: 365*86400 s/yr)
        self.floor = floor_annual / math.sqrt(365 * 86400)
        self.timeout = timeout
        self.long_weight = long_weight
        self.long_min = long_min
        self.range_weight = range_weight
        self.session = requests.Session()
        self.sigma: float | None = None

    def refresh(self) -> float:
        """EWMA volatility of 1-minute log returns, scaled to per-second. Blocking."""
        try:
            r = self.session.get(f"{CB}/products/{self.product}/candles",
                                 params={"granularity": 60}, timeout=self.timeout)
            r.raise_for_status()
            # Coinbase returns the latest 300 candles: enough for long_min <= 299
            candles = sorted(r.json(), key=lambda c: c[0])
            # candle rows: [time, low, high, open, close, volume]
            sigma = blended_sigma([c[4] for c in candles], self.ewma_lambda, self.floor,
                                  self.lookback_min, self.long_weight, self.long_min,
                                  highs=[c[2] for c in candles], lows=[c[1] for c in candles],
                                  range_weight=self.range_weight)
            if sigma is not None:
                self.sigma = sigma
        except (requests.RequestException, ValueError, KeyError, IndexError):
            pass  # keep the previous estimate
        return self.get()

    def get(self) -> float:
        return self.sigma if self.sigma is not None else self.floor * 2.5
