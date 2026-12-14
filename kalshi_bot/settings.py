"""User settings (settings.json next to the app) and how they map to a bot Config."""
from __future__ import annotations

import json
import os
from dataclasses import fields

from .config import DEFAULT_SERIES, Config

SETTINGS_FILE = "settings.json"

COIN_NAMES = {
    "KXBTC15M": ("Bitcoin", "BTC"),
    "KXETH15M": ("Ethereum", "ETH"),
    "KXSOL15M": ("Solana", "SOL"),
    "KXXRP15M": ("XRP", "XRP"),
}

# Risk presets shown to beginners. Anything changed by hand becomes "Custom".
PRESETS = {
    "Cautious": {"max_cost_per_market": 10.0, "max_cost_per_window": 25.0,
                 "daily_loss_limit": 20.0, "min_edge": 0.06, "kelly_fraction": 0.15},
    "Balanced": {"max_cost_per_market": 25.0, "max_cost_per_window": 60.0,
                 "daily_loss_limit": 50.0, "min_edge": 0.04, "kelly_fraction": 0.25},
    "Aggressive": {"max_cost_per_market": 50.0, "max_cost_per_window": 120.0,
                   "daily_loss_limit": 100.0, "min_edge": 0.03, "kelly_fraction": 0.35},
}

# Advanced fields: (config name, label, help text, unit/scale)
ADVANCED = [
    ("min_edge", "Minimum advantage per bet", "Only bet when the bot's estimate beats the price by "
     "at least this much, after fees. Higher = fewer, safer bets.", "cents"),
    ("kelly_fraction", "Bet sizing (Kelly fraction)", "Share of the mathematically 'optimal' bet "
     "size to use. 0.25 = a quarter, which is much safer than full size.", "x"),
    ("max_contracts_per_order", "Max contracts per order", "Hard cap on any single order.", "n"),
    ("max_entries_per_market", "Max bets per coin per round", "How many separate times the bot may "
     "add to one round's bet.", "n"),
    ("entry_cooldown_s", "Wait between bets (seconds)", "Minimum pause before adding to the same "
     "round's bet.", "s"),
    ("skip_first_s", "Skip the first N seconds of a round", "The start price is still being "
     "measured at the very beginning of each round.", "s"),
    ("skip_last_s", "Skip the last N seconds of a round", "Too late to get a fair fill.", "s"),
    ("min_price", "Lowest price to buy", "Skip near-certain outcomes (in dollars, 0.05 = 5c).", "$"),
    ("max_price", "Highest price to buy", "Skip near-certain outcomes (0.95 = 95c).", "$"),
    ("min_spread_ok", "Widest acceptable buy/sell gap", "Skip markets where buy and sell prices "
     "are further apart than this (in dollars).", "$"),
    ("vol_multiplier", "Safety factor on price swings", "Above 1 makes the bot assume prices move "
     "more than recent history, so it is less confident.", "x"),
]

DEFAULTS = {
    "mode": "practice",            # practice | demo | real
    "key_id": "",
    "key_path": "",
    "key_env": "prod",             # which Kalshi the key belongs to: prod | demo
    "coins": list(DEFAULT_SERIES),
    "preset": "Balanced",
    "paper_bankroll": 500.0,
    **PRESETS["Balanced"],
    **{name: getattr(Config(), name) for name, *_ in ADVANCED},
    "early_exit": True,
    "self_learn": True,
    "quiet_times_et": "08:30",
    "auto_update": True,
    "first_run": True,
}


def load() -> dict:
    s = dict(DEFAULTS)
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as fh:
                s.update(json.load(fh))
        except (OSError, ValueError):
            pass
    elif os.path.exists(".env"):  # carry over keys from the older .env setup
        with open(".env") as fh:
            for line in fh:
                if "=" in line and not line.strip().startswith("#"):
                    k, v = (x.strip().strip('"').strip("'") for x in line.split("=", 1))
                    if k == "KALSHI_KEY_ID":
                        s["key_id"] = v
                    elif k == "KALSHI_PRIVATE_KEY_PATH":
                        s["key_path"] = v
                    elif k == "KALSHI_ENV" and v in ("prod", "demo"):
                        s["key_env"] = v
    return s


def save(s: dict) -> None:
    with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=2)


def has_key(s: dict) -> bool:
    return bool(s.get("key_id") and s.get("key_path") and os.path.exists(s["key_path"]))


def to_config(s: dict) -> Config:
    """Build the bot Config for the selected mode. Raises ValueError with a friendly message."""
    mode = s["mode"]
    coins = {c: DEFAULT_SERIES[c] for c in s.get("coins", []) if c in DEFAULT_SERIES}
    if not coins:
        raise ValueError("Pick at least one coin in Settings.")
    key_ok = has_key(s)
    if mode in ("demo", "real") and not key_ok:
        raise ValueError("This mode needs a Kalshi API key. Add it in Settings first.")
    if mode == "demo" and s["key_env"] != "demo":
        raise ValueError("Kalshi Demo needs a key created on demo.kalshi.co. In Settings, "
                         "set 'This key is for' to Kalshi Demo.")
    if mode == "real" and s["key_env"] != "prod":
        raise ValueError("Real-money trading needs a key from kalshi.com (not the demo site).")

    cfg = Config(series=coins)
    for f in fields(Config):  # copy numeric settings (limits, advanced) onto the config
        cur = getattr(cfg, f.name)
        if f.name in s and isinstance(cur, (int, float)) and not isinstance(cur, bool):
            setattr(cfg, f.name, type(cur)(s[f.name]))
        elif f.name in ("early_exit", "self_learn", "quiet_times_et") and f.name in s:
            setattr(cfg, f.name, type(cur)(s[f.name]))
    if mode == "practice":
        cfg.mode, cfg.env = "paper", "prod"
        # A real-Kalshi key unlocks the better feed; a demo key can't read real markets.
        if key_ok and s["key_env"] == "prod":
            cfg.key_id, cfg.private_key_path = s["key_id"], s["key_path"]
    else:
        cfg.mode = "live"
        cfg.env = "demo" if mode == "demo" else "prod"
        cfg.key_id, cfg.private_key_path = s["key_id"], s["key_path"]
    return cfg
