"""Risk guards: live volatility, jump detection and scheduled-news pauses."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone


def realized_sigma(secs, now: float, window_s: float = 300.0, step_s: int = 5) -> tuple[float | None, int]:
    """Per-second volatility from `step_s`-second log returns over the last `window_s` seconds.

    secs: sequence of (unix_second, price), one point per second (last price that second).
    Returns (sigma, number of returns used); sigma is None with fewer than 20 returns.
    """
    pts = {s: p for s, p in secs if s >= now - window_s}
    if len(pts) < 2:
        return None, 0
    keys = sorted(pts)
    rets, cur, last_p = [], None, None
    for s in range(keys[0], keys[-1] + 1):
        cur = pts.get(s, cur)                      # carry the last price through quiet seconds
        if (s - keys[0]) % step_s:
            continue
        if last_p is not None and cur > 0 and last_p > 0:
            rets.append(math.log(cur / last_p))
        last_p = cur
    if len(rets) < 20:
        return None, len(rets)
    var = sum(r * r for r in rets) / len(rets)
    return math.sqrt(var / step_s), len(rets)


def jump_z(secs, now: float, sigma_per_s: float, lookback_s: int = 10) -> float:
    """Size of the move over the last `lookback_s` seconds in standard deviations."""
    if not secs or sigma_per_s <= 0:
        return 0.0
    latest_s, latest_p = secs[-1]
    past = None
    for s, p in reversed(secs):
        if s <= latest_s - lookback_s:
            past = p
            break
    if past is None or past <= 0:
        return 0.0
    return abs(math.log(latest_p / past)) / (sigma_per_s * math.sqrt(lookback_s))


# ------------------------------------------------------------ US Eastern time without tzdata
def _nth_sunday(year: int, month: int, n: int) -> datetime:
    d = datetime(year, month, 1)
    d += timedelta(days=(6 - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def et_offset_hours(ts: float) -> int:
    """-4 during US daylight time (2nd Sunday of March to 1st Sunday of November, 2am local), else -5."""
    utc = datetime.fromtimestamp(ts, timezone.utc).replace(tzinfo=None)
    y = utc.year
    start = _nth_sunday(y, 3, 2) + timedelta(hours=2 + 5)   # 2am EST in UTC
    end = _nth_sunday(y, 11, 1) + timedelta(hours=2 + 4)    # 2am EDT in UTC
    return -4 if start <= utc < end else -5


def quiet_reason(ts: float, times_et: str, before_s: float, after_s: float) -> str | None:
    """Return the event time (HH:MM ET) if `ts` is inside a weekday news pause, else None."""
    if not times_et.strip():
        return None
    local = datetime.fromtimestamp(ts, timezone.utc) + timedelta(hours=et_offset_hours(ts))
    if local.weekday() >= 5:
        return None
    for t in times_et.split(","):
        t = t.strip()
        if not t:
            continue
        try:
            hh, mm = (int(x) for x in t.split(":"))
        except ValueError:
            continue
        ev = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if -before_s <= (local - ev).total_seconds() <= after_s:
            return t
    return None


