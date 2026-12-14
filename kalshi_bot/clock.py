"""Exchange-synchronized clock.

Kalshi rejects signed requests whose timestamp is off from its own clock, and the
bot's "time left in the round" comes from Kalshi's close times. If the PC clock is
wrong, both break. sync() measures the offset to Kalshi's clock from the HTTP Date
header and now() returns PC time corrected by it.
"""
from __future__ import annotations

import logging
import time
from datetime import timezone
from email.utils import parsedate_to_datetime

log = logging.getLogger("bot")

offset = 0.0          # seconds to add to the PC clock to get Kalshi's time
synced = False


def now() -> float:
    return time.time() + offset


def estimate_offset(samples: list[tuple[float, float, int]]) -> tuple[float, float]:
    """(offset, uncertainty) from (local_send, local_recv, server_whole_second) samples.

    The server second D was stamped at some moment in [send, recv], and the true server
    time then was in [D, D + 1). So offset is in [D - recv, D + 1 - send]; intersecting
    the intervals of several samples narrows it.
    """
    lo, hi = -1e18, 1e18
    for t0, t1, d in samples:
        lo = max(lo, d - t1)
        hi = min(hi, d + 1 - t0)
    if lo > hi:                       # inconsistent (clock jumped mid-measurement): use the last one
        t0, t1, d = samples[-1]
        lo, hi = d - t1, d + 1 - t0
    return (lo + hi) / 2, (hi - lo) / 2


def sync(session, url: str, n: int = 6, timeout: float = 5.0) -> float:
    """Measure and apply the offset to the server behind `url`. Returns the offset."""
    global offset, synced
    samples = []
    for i in range(n):
        t0 = time.time()
        r = session.get(url, timeout=timeout)
        t1 = time.time()
        date = r.headers.get("Date")
        if date:
            dt = parsedate_to_datetime(date)
            if dt.tzinfo is None:             # "GMT" can parse as naive; HTTP dates are always UTC
                dt = dt.replace(tzinfo=timezone.utc)
            samples.append((t0, t1, int(dt.timestamp())))
        if i < n - 1:
            time.sleep(0.17)          # spread samples across second boundaries
    if not samples:
        return offset
    off, err = estimate_offset(samples)
    offset, synced = off, True
    if abs(off) > 2.0:
        log.warning("Your PC clock is %.1f seconds %s Kalshi's. The bot corrects for this, but "
                    "turning on 'Set time automatically' in Windows Settings is recommended.",
                    abs(off), "ahead of" if off < 0 else "behind")
    else:
        log.info("Clock synced with Kalshi: offset %+.2fs (+/- %.2fs)", off, err)
    return off
