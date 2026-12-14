"""Spot-price edge strategy: buy whichever side the market underprices vs. the model."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .config import Config
from .model import fee_per_contract, kelly_fraction


def parse_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


@dataclass
class Quote:
    ticker: str
    open_ts: float
    close_ts: float
    strike: float | None
    yes_bid: float
    yes_ask: float
    yes_bid_size: float
    yes_ask_size: float

    @classmethod
    def from_market(cls, m: dict) -> "Quote":
        return cls(
            ticker=m["ticker"],
            open_ts=parse_ts(m["open_time"]),
            close_ts=parse_ts(m["close_time"]),
            strike=f(m.get("floor_strike"), None),
            yes_bid=f(m.get("yes_bid_dollars")),
            yes_ask=f(m.get("yes_ask_dollars")),
            yes_bid_size=f(m.get("yes_bid_size_fp")),
            yes_ask_size=f(m.get("yes_ask_size_fp")),
        )

    # Buying NO lifts the NO ask, which is the YES bid seen from the other side.
    @property
    def no_ask(self) -> float:
        return 1.0 - self.yes_bid if self.yes_bid > 0 else 0.0


@dataclass
class Signal:
    buy_yes: bool
    price: float          # price paid per contract for the chosen side
    yes_price: float      # the order's YES-denominated limit price
    p_win: float
    edge: float           # p_win - price - fee/contract
    max_size: float       # contracts available at that price
    kelly: float


def evaluate(q: Quote, p_yes: float, cfg: Config) -> tuple[Signal | None, str]:
    if q.yes_bid <= 0 or q.yes_ask <= 0 or q.yes_ask >= 1:
        return None, "one-sided book"
    if q.yes_ask - q.yes_bid > cfg.min_spread_ok:
        return None, f"spread {q.yes_ask - q.yes_bid:.2f} too wide"

    candidates = []
    # YES at the YES ask
    c = q.yes_ask
    e = p_yes - c - fee_per_contract(c, cfg.fee_rate)
    candidates.append(Signal(True, c, q.yes_ask, p_yes, e, q.yes_ask_size,
                             kelly_fraction(p_yes, c + fee_per_contract(c, cfg.fee_rate))))
    # NO at the NO ask (= 1 - YES bid)
    c = q.no_ask
    e = (1 - p_yes) - c - fee_per_contract(c, cfg.fee_rate)
    candidates.append(Signal(False, c, q.yes_bid, 1 - p_yes, e, q.yes_bid_size,
                             kelly_fraction(1 - p_yes, c + fee_per_contract(c, cfg.fee_rate))))

    best = max(candidates, key=lambda s: s.edge)
    if best.edge < cfg.min_edge:
        return None, f"edge {best.edge:+.3f} < {cfg.min_edge}"
    if not (cfg.min_price <= best.price <= cfg.max_price):
        return None, f"price {best.price:.2f} outside band"
    return best, "ok"
