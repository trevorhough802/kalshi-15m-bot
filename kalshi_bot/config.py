from __future__ import annotations

import os
from dataclasses import dataclass, field

# Kalshi series -> Coinbase product (no-key spot proxy + volatility candles)
DEFAULT_SERIES = {
    "KXBTC15M": "BTC-USD",
    "KXETH15M": "ETH-USD",
    "KXSOL15M": "SOL-USD",
    "KXXRP15M": "XRP-USD",
}
# Kalshi series -> CF Benchmarks index the market settles on (streamed over Kalshi's WebSocket)
CF_INDEX = {
    "KXBTC15M": "BRTI",
    "KXETH15M": "ETHUSD_RTI",
    "KXSOL15M": "SOLUSD_RTI",
    "KXXRP15M": "XRPUSD_RTI",
}


@dataclass
class Config:
    # --- connection
    env: str = "prod"                      # prod | demo (Kalshi environment)
    mode: str = "paper"                    # paper | live
    key_id: str | None = None
    private_key_path: str | None = None
    series: dict = field(default_factory=lambda: dict(DEFAULT_SERIES))
    # auto: Kalshi WebSocket (order book + CF index) when an API key is set, else Coinbase WS
    #       spot + Kalshi REST quotes. kalshi / coinbase force one or the other.
    feed: str = "auto"
    ws_url: str | None = None              # override Kalshi WS URL (tests)

    # --- loop (event-driven: every feed update triggers an evaluation)
    min_eval_interval_s: float = 0.1       # per series, caps evaluations at 10/s
    heartbeat_s: float = 1.0               # re-evaluate at least this often (time decay)
    rest_quote_interval_s: float = 1.0     # no-key mode: Kalshi REST quote polling
    market_refresh_s: float = 30.0         # key mode: REST cross-check of market metadata
    snapshot_every_s: float = 30.0         # model-vs-market calibration samples
    max_spot_age_s: float = 5.0
    max_quote_age_s: float = 3.0           # no-key mode: REST quote freshness
    status_log_interval_s: float = 2.0     # verbose status lines per series

    # --- model
    basis_bps: float = 2.0                 # Coinbase vs. CF RTI tracking noise (no-key mode)
    basis_bps_index: float = 0.3           # residual noise when streaming the CF index itself
    vol_multiplier: float = 1.15           # >1 = more conservative (fatter tails)
    fee_rate: float = 0.07                 # Kalshi quadratic taker fee coefficient

    # --- entry rules
    min_edge: float = 0.04                 # prob edge after fees, per contract
    min_price: float = 0.05                # don't buy below 5c or above 95c
    max_price: float = 0.95
    skip_first_s: float = 60.0             # strike is still being averaged in
    skip_last_s: float = 20.0
    min_spread_ok: float = 0.06            # skip if the book is wider than this

    # --- sizing / risk
    kelly_fraction: float = 0.25
    paper_bankroll: float = 500.0
    max_contracts_per_order: int = 50
    max_cost_per_market: float = 25.0
    max_cost_per_window: float = 60.0      # across all series in one 15-min window
    max_entries_per_market: int = 3
    entry_cooldown_s: float = 20.0
    daily_loss_limit: float = 50.0
    kill_switch_file: str = "STOP"

    db_path: str = "bot.db"

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        c = cls(
            env=os.getenv("KALSHI_ENV", "prod"),
            key_id=os.getenv("KALSHI_KEY_ID") or None,
            private_key_path=os.getenv("KALSHI_PRIVATE_KEY_PATH") or None,
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(c, k, v)
        return c
