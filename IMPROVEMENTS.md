# Improvement log

## 2026-12-19 14:00 - backtest harness + fat-tailed (Student-t) probabilities

**Harness:** `tools/backtest.py` (public data only; cache in git-ignored `tools/cache/`). Last 8 days of settled
KXBTC/ETH/SOL/XRP 15m markets, evaluated at tau = 600/300/120/60 s with 1-minute Coinbase candles only (no lookahead),
70/30 chronological split (12,160 rows; 3,648 held-out). Limits: no per-second data, so the live 5s realized-vol blend and
the settlement-minute running average are not reproduced; tau<60 is not scored. Kalshi 1-min bid/ask mid is the benchmark.

**Tried (held-out, all coins/taus):**

| variant | Brier | log loss | cal. error |
|---|---|---|---|
| baseline (normal, vol x1.15) | 0.1149 | 0.4206 | 0.0389 |
| vol multiplier tuned on train (0.9) | 0.1133 | 0.4178 | 0.0250 |
| Platt scaling (a=1.35) | 0.1132 | 0.4181 | 0.0219 |
| **Student-t, 4 df, vol x1.15 (ADOPTED)** | **0.1134** | **0.4074** | 0.0237 |
| Student-t, vol x1.0 | 0.1134 | 0.4081 | 0.0225 |
| *Kalshi market mid (3,385 rows)* | *0.1069* | *0.3307* | *0.0121* |

Adopted version per bucket (log loss, baseline -> t4 @1.0; the 1.15 run is the same within 0.001): tau600 0.627->0.617,
tau300 0.481->0.457, tau120 0.339->0.330, tau60 0.236->0.229; every coin improved (BTC 0.448->0.436, ETH 0.460->0.452,
SOL 0.388->0.377, XRP 0.387->0.367). Calibration error improved in every bucket.

**Adopted:** `Config.fat_tails = True` (t4 scaled to unit variance, used only while the settlement minute is not yet
partly known; normal kept inside it since an average is closer to normal). Same vol multiplier, so no risk setting changed.
Not adopted: lowering vol_multiplier to 0.9 (more confident = more aggressive, and the backtest can't see the live 5s
vol that the bot max()es in) and Platt (similar to the bot's self-learning layer).

**Key finding:** the market itself is still clearly better than the model (log loss 0.33 vs 0.41). The model sees
a 1-min-stale Coinbase price here; live it has the CF index stream, so the gap is probably smaller live - check with bot.db.

**Next ideas, ranked:**
1. Use bot.db snapshots (model vs market with live feeds) to measure the true live gap; none was found on this machine yet.
2. Blend/shrink toward market price (logit-space weight fitted on train) - likely biggest accuracy gain, but reduces apparent edge; decide deliberately.
3. Short-horizon momentum/mean reversion (ret5 is already in the harness rows) and weekday/hour vol seasonality.
