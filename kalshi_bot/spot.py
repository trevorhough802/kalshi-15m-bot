"""Volatility estimate from Coinbase 1-minute candles (public REST, no key).

Refreshed once a minute in a worker thread; not on the latency-critical path.
"""
from __future__ import annotations

import math

import requests

CB = "https://api.exchange.coinbase.com"


def ewma_sigma(closes, ewma_lambda: float = 0.94, floor: float = 0.0) -> float | None:
    """Per-second EWMA volatility from consecutive 1-minute closes (oldest first).

    None with fewer than 10 returns. Shared by the live bot and tools/backtest.py.
    """
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(rets) < 10:
        return None
    var = sum(x * x for x in rets[:10]) / 10.0  # seed
    for x in rets[10:]:
        var = ewma_lambda * var + (1 - ewma_lambda) * x * x
    return max(math.sqrt(var / 60.0), floor)


class VolEstimator:
    def __init__(self, product: str, lookback_min: int = 90, ewma_lambda: float = 0.94,
                 floor_annual: float = 0.20, timeout: float = 4.0):
        self.product = product
        self.lookback_min = lookback_min
        self.ewma_lambda = ewma_lambda
        # floor in per-second units (crypto trades 24/7: 365*86400 s/yr)
        self.floor = floor_annual / math.sqrt(365 * 86400)
        self.timeout = timeout
        self.session = requests.Session()
        self.sigma: float | None = None

    def refresh(self) -> float:
        """EWMA volatility of 1-minute log returns, scaled to per-second. Blocking."""
        try:
            r = self.session.get(f"{CB}/products/{self.product}/candles",
                                 params={"granularity": 60}, timeout=self.timeout)
            r.raise_for_status()
            candles = sorted(r.json(), key=lambda c: c[0])[-self.lookback_min:]
            sigma = ewma_sigma([c[4] for c in candles], self.ewma_lambda, self.floor)
            if sigma is not None:
                self.sigma = sigma
        except (requests.RequestException, ValueError, KeyError, IndexError):
            pass  # keep the previous estimate
        return self.get()

    def get(self) -> float:
        return self.sigma if self.sigma is not None else self.floor * 2.5
