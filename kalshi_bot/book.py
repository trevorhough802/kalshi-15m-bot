"""Local Kalshi order book built from orderbook_snapshot / orderbook_delta messages.

We subscribe with use_yes_price=true, so both sides are quoted in YES prices:
  yes levels = resting bids to buy YES        -> best YES bid = max price
  no levels  = resting bids to buy NO, shown at the YES price they trade at
                                              -> best YES ask = min price
"""
from __future__ import annotations

import time
from . import clock


def _p(x) -> float:
    return round(float(x), 4)


class OrderBook:
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.yes: dict[float, float] = {}   # YES bids: price -> size
        self.no: dict[float, float] = {}    # NO bids at YES-equivalent price -> size
        self.seq: int | None = None
        self.ready = False
        self.updated = 0.0

    def apply_snapshot(self, msg: dict) -> None:
        self.yes = {_p(p): float(s) for p, s in msg.get("yes_dollars_fp") or []}
        self.no = {_p(p): float(s) for p, s in msg.get("no_dollars_fp") or []}
        self.ready = True
        self.updated = clock.now()

    def apply_delta(self, msg: dict) -> None:
        book = self.yes if msg["side"] == "yes" else self.no
        p = _p(msg["price_dollars"])
        size = book.get(p, 0.0) + float(msg["delta_fp"])
        if size <= 1e-9:
            book.pop(p, None)
        else:
            book[p] = size
        self.updated = clock.now()

    def top(self) -> tuple[float, float, float, float]:
        """(yes_bid, yes_bid_size, yes_ask, yes_ask_size); zeros when a side is empty."""
        if self.yes:
            bid = max(self.yes)
            bid_sz = self.yes[bid]
        else:
            bid, bid_sz = 0.0, 0.0
        if self.no:
            ask = min(self.no)
            ask_sz = self.no[ask]
        else:
            ask, ask_sz = 0.0, 0.0
        return bid, bid_sz, ask, ask_sz

    def crossed(self) -> bool:
        bid, _, ask, _ = self.top()
        return bid > 0 and ask > 0 and bid >= ask
