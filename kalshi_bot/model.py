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


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(x: float, df: float) -> float:
    """CDF of Student's t with `df` degrees of freedom (unscaled)."""
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + x * x))
    return 1.0 - tail if x >= 0 else tail


def std_cdf(z: float, tail_df: float = 0.0) -> float:
    """CDF of a unit-variance shock: normal, or Student-t rescaled to variance 1 when tail_df > 2."""
    if tail_df and tail_df > 2.0:
        return student_t_cdf(z * math.sqrt(tail_df / (tail_df - 2.0)), tail_df)
    return norm_cdf(z)


def prob_yes(spot: float, strike: float, tau_s: float, sigma_per_s: float,
             realized_avg: float | None = None, basis_bps: float = 2.0,
             realized_n: float | None = None, tail_df: float = 0.0) -> float:
    """P(settlement average >= strike).

    realized_avg / realized_n: average and number of seconds of the settlement
    minute already observed (n defaults to 60 - tau).
    tail_df: 0 = normal shocks; > 2 = Student-t shocks with that many degrees of freedom,
    scaled to the same variance (fatter tails, more mass near the middle).
    """
    tau = max(tau_s, 0.0)
    var_spot = (sigma_per_s * spot) ** 2
    if tau > AVG_WINDOW_S or realized_avg is None:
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
    return 1.0 - std_cdf((strike - mean) / math.sqrt(var), tail_df)


def reversion_spot(spot: float, past_spot: float | None, lookback_s: float, k: float, tau_s: float) -> float:
    """Spot shifted by a short-horizon drift mu = k * log(spot / past_spot) / lookback_s
    (k < 0: mean reversion), applied over the time that drives the settlement average
    (time to the averaging window plus half the part of the window still to come).

    Fed only into the market blend: alone it hurts the model, but Kalshi's price overreacts to
    the last ~15 minutes of movement, and this lets the blend lean against that. k = 0 is off.
    """
    if not k or past_spot is None or past_spot <= 0 or spot <= 0 or lookback_s <= 0:
        return spot
    tau = max(tau_s, 0.0)
    h = max(tau - AVG_WINDOW_S, 0.0) + min(tau, AVG_WINDOW_S) / 2.0
    mu = k * math.log(spot / past_spot) / lookback_s
    return spot * math.exp(mu * h)


def horizon_vol_scale(tau_s: float, short_mult: float = 1.0,
                      short_tau_s: float = 120.0, long_tau_s: float = 300.0) -> float:
    """Volatility multiplier by time to close, relative to the base vol_multiplier.

    1.0 with long_tau_s or more left, `short_mult` with short_tau_s or less left, linear in
    between (so the price doesn't jump as a round crosses a boundary). short_mult = 1 is off.
    """
    if short_mult == 1.0 or tau_s >= long_tau_s:
        return 1.0
    if tau_s <= short_tau_s:
        return short_mult
    w = (tau_s - short_tau_s) / (long_tau_s - short_tau_s)
    return short_mult + w * (1.0 - short_mult)


def _logit(x: float, lo: float) -> float:
    x = min(max(x, lo), 1.0 - lo)
    return math.log(x / (1.0 - x))


def market_blend(p: float, yes_bid: float, yes_ask: float, w_model: float = 1.0, w_mid: float = 0.0) -> float:
    """Blend the model with the market: sigmoid(w_model * logit(p) + w_mid * logit(mid)).

    Used only when the book is two-sided (0 < bid <= ask < 1); otherwise, or with the "off"
    weights (1, 0), p is returned unchanged. Same form as the self-learner (learner.py).
    """
    if (w_model == 1.0 and w_mid == 0.0) or not (0 < yes_bid <= yes_ask < 1):
        return p
    z = w_model * _logit(p, 1e-4) + w_mid * _logit((yes_bid + yes_ask) / 2, 0.01)
    q = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    return min(max(q, 0.001), 0.999)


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
