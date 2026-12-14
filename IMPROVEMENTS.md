# Model improvement log

Each entry: what was tried, held-out metrics before → after, adopted or not, and the queue of
next ideas. Metrics come from `tools/backtest.py` (public Kalshi + Coinbase data, chronological
split: tune on the oldest 70% of markets, report on the newest 30%). Lower is better for Brier,
log loss (LL) and ECE (expected calibration error).

Reproduce: `C:\venvs\kalshi\Scripts\python -m tools.backtest --days 14 --variant current`
(and `--variant v1.4.2` for the model before this change).

---

## 2026-12-14: backtest harness + volatility scale and Student-t tails (ADOPTED)

**Data.** 14 days to 2026-12-14 00:00 UTC, 1,329 settled markets per coin (BTC, ETH, SOL, XRP),
evaluated at 600/300/120/60 s before close using only Coinbase 1-minute candles that had finished
by then. 21,264 evaluations: 14,880 train, 6,384 held-out. Kalshi's own price comes from 1-minute
market candlesticks (`/markets/candlesticks`, batched).

**Finding.** The v1.4.2 model was *under-confident*. On held-out data, rounds it priced at 15%
went UP 10% of the time, and rounds at 85% went UP 91%. The 1.15 volatility "safety factor"
overstated how far prices move. The user's own paper snapshots (112 rounds, `bot.db`) showed the
model and the market about level on Brier.

**Change.** `Config.vol_multiplier` 1.15 → 1.0. New `Config.tail_df = 10.0`: price moves are
Student-t with 10 degrees of freedom, at the same variance (`model.std_cdf`). Set `tail_df = 0`
for the old normal model. Both values were picked by a grid on the training split only (tail_df
in {0, 3, 4, 6, 10} × vol_multiplier in {0.8 … 1.15}). Training-best: df = 10, vm = 1.0.

**Held-out results (6,384 evaluations):**

| | v1.4.2 (vm 1.15, normal) | new (vm 1.0, t10) | ablation: vm 1.0, normal |
|---|---|---|---|
| Brier | 0.11184 | **0.11018** | 0.11058 |
| Log loss | 0.34540 | **0.33991** | 0.34109 |
| ECE | 0.0348 | **0.0140** | 0.0191 |
| 600 s left: Brier / LL / ECE | 0.19263 / 0.56892 / 0.046 | 0.19033 / 0.56335 / 0.030 | |
| 300 s left | 0.13393 / 0.41499 / 0.035 | 0.13241 / 0.40927 / 0.015 | |
| 120 s left | 0.08159 / 0.26322 / 0.029 | 0.08028 / 0.25821 / 0.016 | |
| 60 s left | 0.03919 / 0.13444 / 0.030 | 0.03770 / 0.12880 / 0.019 | |
| BTC / ETH / SOL / XRP Brier | .10851 / .10651 / .11822 / .11411 | .10629 / .10400 / .11742 / .11301 | |

- It improves every time bucket and every coin, and calibration error falls in every bucket.
- Bootstrap over markets (2,000 resamples): the gain was positive in all of them, for both Brier and LL.
- It holds in both halves of the held-out period: Brier 0.11209 → 0.11096 and 0.11158 → 0.10941.
- Cross-check on the user's own paper snapshots (7,198 with more than 60 s left; these include the
  live 5-second volatility the public data lacks): Brier 0.15936 → 0.15710, LL 0.47496 → 0.46670.
- **Versus the market**, on held-out rows where Kalshi had a two-sided book (5,563): the model's
  Brier went 0.12834 → 0.12644, against the market's 0.12439. The market still wins at 10 and 5
  minutes left. The model wins at 2 minutes and 1 minute left, but there the book is often
  one-sided, so that comparison favours the model.

**Caveats.**
- The backtest scores no-key mode, at minute boundaries, using the candle EWMA only. Live, the
  bot uses max(candle EWMA, 5-second realized volatility), which is higher still. So the live
  model was even more under-confident, and the change points the same way there. The bot.db
  cross-check supports this.
- Existing installs keep their saved `vol_multiplier` (1.15) in `settings.json` until the user
  sets Settings → Advanced → "Safety factor on price swings" to 1.0. `tail_df` applies to
  everyone.
- **Risk note for the user:** a better-calibrated, more confident model will find a 4¢ edge
  more often, so expect somewhat more trades. Bet sizes, limits, Kelly fraction and `min_edge`
  are unchanged. Watch practice mode before using real money.
- The exit scenario band (0.7×–1.6× volatility) is unchanged. It now brackets a lower centre.

**Next ideas, ranked**
1. **Use the market price.** The market still beats the model with 5–10 minutes left. Try a
   logistic blend `logit(p) = a·logit(model) + b·logit(mid)`, fitted on the training split.
   Alternatively, use the market's implied volatility as a volatility input. This is the
   biggest remaining gap. Only adopt it if per-coin gains hold, and check how it changes edges.
2. **Spot freshness and short-horizon drift.** The harness uses the last 1-minute close, which can
   be up to 60 s old. Test using the candle's (high+low+close)/3 and a small momentum or
   mean-reversion term on the last 1–5 minutes of returns. Also check the 0.3–0.4 bin at 600 s,
   which still ran ~5 points high.
3. **Volatility estimator.** Grid the EWMA λ (0.94 now) and lookback (90 min), and add an
   hour-of-day seasonal factor (US open and news hours). Consider a range-based estimator
   (Parkinson, using candle high/low) that uses more of each candle's information.
