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
    snapshot_every_s: float = 10.0         # model-vs-market calibration samples
    max_spot_age_s: float = 5.0
    max_quote_age_s: float = 3.0           # no-key mode: REST quote freshness
    status_log_interval_s: float = 2.0     # verbose status lines per series

    # --- model
    basis_bps: float = 2.0                 # Coinbase vs. CF RTI tracking noise (no-key mode)
    basis_bps_index: float = 0.3           # residual noise when streaming the CF index itself
    # Backtest (tools/backtest.py, 14 days x 4 coins, held-out newest 30%): 1.15 made the model
    # under-confident; 1.0 with mild Student-t tails scored best (see IMPROVEMENTS.md).
    vol_multiplier: float = 1.0            # >1 = assume bigger price swings (less confident)
    tail_df: float = 10.0                  # Student-t degrees of freedom for price moves; 0 = normal
    # Near the close the model was over-dispersed: an extra scale with <= 2 min left (linear ramp
    # from 5 min) improved held-out Brier 0.10900 -> 0.10875 (30-day backtest). 1.0 = off.
    vol_multiplier_short: float = 0.85
    vol_long_weight: float = 0.0           # blend this share of long-run variance into the EWMA vol; 0 = off
    vol_long_min: int = 240                # long-run variance window, minutes (<= 299: one Coinbase call)
    vol_range_weight: float = 0.0          # mix this share of the candle high/low (Parkinson) variance into the EWMA; 0 = off
    # Static blend with the market mid (two-sided book only), fitted on the oldest 70% of 30 days of
    # public history: p = sigmoid(w_model * logit(p_model) + w_mid * logit(mid)). Held-out Brier
    # 0.10875 -> 0.10715, log loss 0.33275 -> 0.32665 (IMPROVEMENTS.md, 2026-12-14 18:00). Used
    # whenever the self-learner is not active (it replaces the raw model as the fallback). (1.0, 0.0) = off.
    market_blend_model: float = 0.22
    market_blend_mid: float = 0.79
    # Lean against the last blend_reversion_min minutes of price movement inside the market blend
    # (model.reversion_spot; two-sided book only, the raw model is unchanged). 0.0 = off.
    blend_reversion: float = 0.0
    blend_reversion_min: int = 15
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

    # --- early exits (no profit target: sell only when the bid beats the model's value of holding)
    early_exit: bool = True
    exit_margin: float = 0.005             # extra cushion per contract for fee rounding
    exit_vol_lo: float = 0.7               # volatility scenarios checked before selling:
    exit_vol_hi: float = 1.6               #   sell only if the bid beats holding in all of them
    exit_basis_mult: float = 2.0           # ...and with this much extra price-feed uncertainty
    exit_min_tau_s: float = 3.0            # no exits in the last seconds (orders may not land)
    exit_cooldown_s: float = 2.0           # between exit attempts in one market

    # --- realistic paper fills
    paper_latency_ms: float = 150.0        # simulated order round trip; prices are re-checked after it
    paper_fill_ratio: float = 0.75         # share of the displayed size we assume we'd actually get

    # --- self-learning: a small correction fitted on settled rounds, refitted after every round;
    #     used only once it has proven more accurate than the market blend (or the raw model) on
    #     rounds it hadn't seen
    self_learn: bool = True
    # Start the self-learner from the market blend above and switch it on only once it beats that
    # blend (False: start from and judge against the raw model, as in v1.5.0).
    learner_prior_blend: bool = True

    # --- price-feed gap learning (no-key mode): Coinbase vs. the settlement index
    learn_basis: bool = True
    basis_prior_n: float = 10.0            # settlements before the learned gap gets half the weight
    basis_window: int = 100                # learn the gap from this many latest settlements per coin
    basis_halflife: float = 0.0            # >0: weight recent settlements more (half-life in rounds); 0 = plain mean

    # --- volatility: live realized vol, jump pauses and scheduled-news pauses
    live_vol_window_s: float = 300.0
    jump_z: float = 6.0                    # a 10-second move this many std devs = jump
    jump_pause_s: float = 120.0            # no new entries for this long after a jump
    quiet_times_et: str = "08:30"          # weekday US news times (ET), comma separated; "" = off
    quiet_before_s: float = 120.0
    quiet_after_s: float = 600.0

    # --- order path
    keep_warm_s: float = 10.0              # live: ping Kalshi so the order connection stays open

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
