# Model improvement log

Harness: `python tools/backtest.py --days 10` (public Kalshi + Coinbase 1-min candles; chronological
70/30 split, tune on train only, report held-out). Caveat: the harness uses the last *completed*
1-minute candle as spot (up to 60 s stale), so absolute scores, especially in extreme bins, are
worse than the live bot's. Compare variants, not absolute numbers. No Kalshi market-price history
or bot.db was available, so the market's own implied probability was not scored yet.

## 2026-12-19 - Student-t (fat-tailed) noise  -> ADOPTED (`tail_df=4.0`)
Baseline was overconfident in the extremes (pred 0.99 -> actual 0.95) and underconfident mid-range
(pred 0.23 -> actual 0.15; pred 0.77 -> actual 0.87). Replaced the normal CDF with a unit-variance
Student-t (df tuned on train: 4; `Config.tail_df`, `None` = old behaviour). Held-out, 10 days, 4 coins, n=4608:

| | Brier | LogLoss |
|---|---|---|
| normal (before) | 0.1117 | 0.3987 |
| t, df=4 (after) | 0.1099 | 0.3861 |
| t, df=4, vol_mult 1.0 (tuned on train, not adopted) | 0.1096 | 0.3859 |

By horizon (Brier before -> after, using vol_mult 1.0 run): 600s .1902->.1882, 300s .1281->.1237, 120s .0813->.0806, 60s .0472->.0460.
Every coin improved (BTC .1190->.1174, ETH .1210->.1191, SOL .1082->.1070, XRP .0986->.0950).
Calibration in mid bins is much closer to the diagonal. Kept vol_multiplier at 1.15 (almost the same gain, no change to an existing setting).
Remaining miss: 0.95+ bin still overconfident in the harness (likely stale-spot artifact; check with live snapshots).

### Next ideas (ranked)
1. Score the market's implied probability (Kalshi candlesticks/trades) and test blending the model with it; also use bot.db snapshots when available.
2. Volatility: EWMA half-life sweep and time-of-day/weekday seasonality; maybe max with a longer window.
3. Short-horizon momentum/mean-reversion term (last-minute drift) and re-tune basis_bps per coin.
