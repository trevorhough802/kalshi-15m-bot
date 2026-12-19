"""Fair-value model for Kalshi 15-minute crypto "up or down" markets.

Settlement: YES if A >= K, where
    A = simple average of the 60 one-second CF Benchmarks RTI prints before close
    K = floor_strike = the same 60-second average before the window opened.

We model the spot price as driftless Brownian motion in price space over the
remaining time (log vs. arithmetic makes no practical difference over 15 min):

  * tau > 60s:  A = S + noise,  Var(A) = s^2 * S^2 * ((tau - 60) + 60/3)
                (diffusion until averaging starts, then the average of a
                 Brownian path over 60s has variance T/3)
  * tau <= 60s: part of the average is already known (R = mean of observed
                prints since close-60s). With r = tau remaining seconds,
                A = ((60 - r) * R + r * F) / 60,  F ~ N(S, s^2 S^2 r / 3)

s is per-second volatility. A basis term covers the gap between our spot feed
(Coinbase) and the RTI composite.
"""
from __future__ import annotations

import math

AVG_WINDOW_S = 60.0


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def t4_cdf(x: float) -> float:
    """CDF of a Student-t distribution with 4 degrees of freedom (closed form)."""
    u = 1.0 + x * x / 4.0
    return 0.5 + 0.375 * x / math.sqrt(u) * (1.0 - x * x / (12.0 * u))


def unit_t4_cdf(z: float) -> float:
    """CDF of a fat-tailed (t4) variable rescaled to unit variance, like a standard normal."""
    return t4_cdf(z * math.sqrt(2.0))


def prob_yes(spot: float, strike: float, tau_s: float, sigma_per_s: float,
             realized_avg: float | None = None, basis_bps: float = 2.0,
             realized_n: float | None = None, fat_tails: bool = False) -> float:
    """P(settlement average >= strike).

    realized_avg / realized_n: average and number of seconds of the settlement
    minute already observed (n defaults to 60 - tau).
    fat_tails: use a unit-variance Student-t (4 df) instead of a normal for the part of the
    path before averaging starts (returns are fat-tailed; backtested on held-out data).
    Once part of the settlement minute is known the average is closer to normal, so the
    normal is kept there.
    """
    cdf = norm_cdf
    tau = max(tau_s, 0.0)
    var_spot = (sigma_per_s * spot) ** 2
    if tau > AVG_WINDOW_S or realized_avg is None:
        if fat_tails:
            cdf = unit_t4_cdf
        mean = spot
        var = var_spot * (max(tau - AVG_WINDOW_S, 0.0) + min(tau, AVG_WINDOW_S) / 3.0)
    else:
        n = AVG_WINDOW_S - tau if realized_n is None else realized_n
        w_future = min(max(1.0 - n / AVG_WINDOW_S, 0.0), 1.0)
        mean = (1.0 - w_future) * realized_avg + w_future * spot
        var = (w_future ** 2) * var_spot * tau / 3.0
    var += (basis_bps * 1e-4 * spot) ** 2
    if var <= 0:
        return 1.0 if mean >= strike else 0.0
    return 1.0 - cdf((strike - mean) / math.sqrt(var))


def taker_fee(price: float, count: int, fee_rate: float = 0.07) -> float:
    """Kalshi quadratic taker fee, rounded up to the cent (conservative)."""
    raw = fee_rate * count * price * (1.0 - price)
    return math.ceil(raw * 100 - 1e-9) / 100.0


def fee_per_contract(price: float, fee_rate: float = 0.07) -> float:
    return fee_rate * price * (1.0 - price)


def kelly_fraction(p_win: float, cost: float) -> float:
    """Kelly fraction of bankroll for a binary contract costing `cost` that pays 1."""
    if cost <= 0 or cost >= 1:
        return 0.0
    return max((p_win - cost) / (1.0 - cost), 0.0)
