# Model improvement log

Each entry: what was tried, held-out metrics before → after, adopted or not, and the queue of
next ideas. Metrics come from `tools/backtest.py` (public Kalshi + Coinbase data, chronological
split: tune on the oldest 70% of markets, report on the newest 30%). Lower is better for Brier,
log loss (LL) and ECE (expected calibration error).

Reproduce: `C:\venvs\kalshi\Scripts\python -m tools.backtest --days 30 --variant current` (since 14:00; earlier entries used `--days 14`)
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

---

## 2026-12-14 12:00: exploration only, nothing adopted (run cut short by usage limit)

This branch also carries the unmerged 07:00 commit (backtest harness, vol 1.0, t10 tails),
rebased onto v1.5.0. One conflict in `bot.py`: `tail_df` is now passed through the self-learner path.
All 92 tests pass. Baseline reproduced exactly: held-out Brier 0.11018, LL 0.33991.

All numbers below come from the **training split only**. The held-out split was not touched.

**Short-horizon momentum / mean reversion: REJECTED.** Shift the spot by k·(last n-minute log
return), with n ∈ {1,2,5,15} and k ∈ {±0.15, ±0.3}. Every non-zero k made training Brier worse
(best 0.10590 at k=0, next 0.10615). The driftless assumption holds. Don't retry this without new data.

**Volatility estimator (training Brier / LL; base 0.10590 / 0.32375):**
- EWMA λ 0.90 to 0.98: flat. The best was λ=0.97 at 0.10581 / 0.32374, which is noise.
- Hour-of-day seasonality, with the profile taken from training candles: full strength was worse
  (0.10607). Half strength gave 0.10573 / 0.32346. Two weeks of data make the profile noisy
  (single spikes at 22–23 UTC).
- **Blend with long-run variance** `var = w·EWMA + (1-w)·mean(r², last N min)` is the best
  candidate. It forms a plateau: N=240, w=0.7 gives 0.10572 / 0.32304, ECE 0.0105 → 0.0095.
  It helps at 600 s (0.19892 → 0.19814) and slightly hurts at 60 s (0.03027 → 0.03051).
  N ≤ 300 fits inside the 300 candles the live `VolEstimator` already fetches, so it needs
  no extra API calls.

**Next ideas, ranked**
1. Implement the blend as `Config.vol_long_weight=0.3`, `vol_long_min=240` (0 = off) in
   `spot.py` (`VolEstimator` + backtest `sigma_at`). Recheck vol_multiplier on training with it,
   then score the held-out split once. Consider using the blend only for tau > 120 s, since it
   hurts at 60 s.
2. Kalshi-implied volatility as an input (the market still wins at 10 and 5 minutes left). Check
   how this overlaps with the v1.5.0 self-learner, which already blends in the market mid.
3. Seasonality fitted on 30+ days with shrinkage (a weekday/US-session factor rather than 24 hourly bins).

---

## 2026-12-14 13:00: blend in long-run volatility (NOT ADOPTED, off by default)

This branch builds on the unmerged 12:00 branch (which carries the 07:00 harness and the
vol 1.0 / t10 change). The baseline reproduced exactly: held-out Brier 0.11018, LL 0.33991.

**Change tried.** `Config.vol_long_weight` / `vol_long_min` (new; `spot.blended_sigma`):
`var = (1-w)·EWMA² + w·mean(r², last N min)`. With N ≤ 299 it fits in the single Coinbase call
the live `VolEstimator` already makes. Off by default (`w = 0`). Backtest variant: `--variant longvol`.

**Tuning (training split only).** It's a flat plateau. N ∈ {180, 240, 299} × w ∈ {0.2 … 0.5}:
training Brier 0.10571–0.10581 against a base of 0.10590, and LL 0.32304–0.32352 against 0.32376.
I took the pre-registered N=240, w=0.3: training Brier 0.10590 → 0.10572, LL 0.32376 → 0.32304.

**Held-out (6,384 evaluations), before → after:**

| | before (EWMA only) | after (w 0.3, N 240) |
|---|---|---|
| Brier | **0.11018** | 0.11020 |
| Log loss | 0.33991 | **0.33952** |
| ECE | **0.0140** | 0.0198 |
| 600 s left: Brier / LL / ECE | 0.19033 / 0.56335 / 0.030 | 0.19041 / 0.56299 / 0.036 |
| 300 s left | 0.13241 / 0.40927 / 0.015 | 0.13206 / 0.40729 / 0.018 |
| 120 s left | 0.08028 / 0.25821 / 0.016 | 0.08034 / 0.25770 / 0.019 |
| 60 s left | 0.03770 / 0.12880 / 0.019 | 0.03799 / 0.13010 / 0.022 |
| BTC / ETH / SOL / XRP Brier | .10629 / .10400 / .11742 / .11301 | .10664 / .10460 / .11703 / .11253 |

- Mixed results. It helped SOL and XRP and hurt BTC and ETH. It helped the newer half of the
  held-out period and hurt the older half.
- Bootstrap over markets: Brier improved in 46% of resamples and LL in 71%. Neither is significant.
- Calibration error rose in every time bucket. **Verdict: rejected.** Both Brier and LL had to
  improve and calibration must not get worse. The code stays in place, switched off, for future
  re-tests on more data.

**Side observation (no changes made).** The held-out calibration table, both before and after,
shows the model is still a little *under-confident* in the middle bins. Rounds priced 0.2–0.3
went UP 20–22% of the time, and rounds at 0.7–0.8 went UP 79–80%. On training, vol_multiplier
0.95 also scored better than 1.0 (with the blend: Brier 0.10569, LL 0.32257). This may be a sign
that 2 weeks of history isn't enough to pin down the scale, so test it on more data first.

**Next ideas, ranked**
1. **Re-fit vol_multiplier and tail_df on a longer window (30+ days)**, using the same 70/30 split.
   Two runs now hint at residual under-confidence (vm 0.95 on training; mid-bin calibration on
   held-out). With more data, the scale estimate is less noisy. Score it on held-out only once.
2. **Market blend / implied volatility.** The market still beats the model at 600 s
   (0.18896 vs 0.19033) and 300 s (0.13022 vs 0.13241). Fit
   `logit p = a·logit(model) + b·logit(mid)` on training. Check how it overlaps with the v1.5.0
   self-learner, which already blends in the mid.
3. **Horizon-dependent vol scale.** The blend helped at 300 s and hurt at 60 s. A single
   per-horizon factor (one for tau > 120 s, one for tau ≤ 120 s), fitted on training, is a
   2-parameter way to get at the same effect.

---

## 2026-12-14 14:00: 30-day refit check + learned feed gap in the backtest (no change to the bot's defaults)

This branch builds on the unmerged 13:00 branch (which carries 07:00 and 12:00). All 101 tests pass.
From now on, use **30 days** (`--days 30`, to 2026-12-14 00:00 UTC): 2,849 markets per coin,
45,584 evaluations (31,904 train / 13,680 held-out).

**1. Refit of vol_multiplier and tail_df on 30 days (idea #1 from 13:00): confirmed, nothing to change.**
On training, vm 1.0 is the best (0.9: 0.10641; 1.0: 0.10630; 1.05: 0.10639), and tail_df 8–12 is flat
around the current 10. The 13:00 hint that vm 0.95 might be better was 2-week noise.

**2. Finding: the backtest left out a correction the bot already makes.** The 30-day calibration table
leaned UP: in most bins, rounds went UP 1–4 points more often than predicted. Cause: Coinbase trades
about 1.2–1.5 bps *below* the CF settlement index for ETH, SOL and XRP (BTC −0.3 bps). That gap
shrank to about 0 over the last 3 days. In no-key mode the live bot already learns this gap
(`feed_adjustment`: the mean of the last 100 settlements, shrunk with `basis_prior_n = 10`), but the
harness didn't. So the harness was scoring a model the bot doesn't actually run.

**Change.** The harness now simulates the learned gap without lookahead. A round's gap counts only
60 s after it closes. The final-minute Coinbase (O+H+L+C)/4 stands in for the bot's tick average.
New variant `--variant nobasis` = the old harness. The window is now a setting, `Config.basis_window = 100`
(it was hard-coded in `ledger.basis_stats`). The value is unchanged.

**Tuning (training only).** basis_window ∈ {10 … 800}: 25–100 is a flat plateau (0.10517–0.10520).
800 is worse (0.10537). basis_prior_n ∈ {0 … 50}: 10–25 is best. **The bot's current values sit on the
plateau, so nothing changes.**

**Effect of the learned gap (old harness → new harness; same model otherwise):**

| | train | held-out |
|---|---|---|
| Brier | 0.10630 → **0.10520** | 0.10913 → **0.10900** |
| Log loss | 0.32598 → **0.32278** | 0.33444 → **0.33381** |
| ECE | 0.0148 → **0.0093** | 0.0106 → **0.0055** |
| 600 s left: Brier / LL / ECE | | 0.19924 / 0.58401 / 0.020 → 0.19940 / 0.58432 / 0.017 |
| 300 s left | | 0.13398 / 0.41239 / 0.019 → 0.13414 / 0.41241 / 0.017 |
| 120 s left | | 0.07142 / 0.23284 / 0.015 → 0.07118 / 0.23179 / 0.018 |
| 60 s left | | 0.03187 / 0.10850 / 0.019 → 0.03128 / 0.10671 / 0.020 |
| BTC / ETH / SOL / XRP Brier | | .10806/.10282/.11317/.11245 → .10834/.10278/.11214/.11273 |

- A large gain on training. On held-out, the gain is small and mixed: overall Brier and log loss
  improve and calibration error halves, but BTC, XRP and the 5–10-minute buckets get slightly worse.
  This is because the gap faded to about 0 during the held-out period, and a 100-round mean lags that.
- It's consistent with the live `basis` table, though that holds only 13 rounds (mean +0.4 bps, sd ≈ 2.5).
- **Verdict.** This changes the harness, not the bot: it now matches live no-key mode (`learn_basis`
  stays on, as it already was). New baseline for future runs: **held-out Brier 0.10900, LL 0.33381,
  ECE 0.0055** (30 days, `--variant current`).

**Training-only side results (not adopted; for the queue):**
- **Volatility scale by horizon.** With 600 s left the best vm is 1.05. At 300 s it's 0.95, and at 120 s and 60 s
  it's ≤ 0.85 (60 s: Brier 0.03503 at 1.0 → 0.03465 at 0.85; ECE 0.0136 → 0.0075). The model is
  over-dispersed near the close, and live it's worse, because the bot also maxes with the 5-second vol.
- **basis_bps.** A smaller noise term helps only at 60 s and 120 s (2.0 → 0: overall training Brier 0.10520 → 0.10507).
  Live, this matters only for the first ~10 rounds, because after that the learned SD replaces it.

**Next ideas, ranked**
1. **A separate volatility scale near the close**: `vol_multiplier_short` for tau ≤ 120 s, fitted on
   training (likely 0.85–0.9). It's one extra parameter with a clear, consistent training signal. Check it on the
   user's `bot.db` snapshots too (13.8k rows with the live sigma, including the 5-second vol, recorded),
   since the public backtest can't see the 5-second part. Adopt only if held-out and snapshots agree.
2. **A faster-adapting gap**: an exponentially weighted mean (half-life ~50 rounds) instead of a 100-round
   flat mean, since the gap drifts (−1.5 → 0 bps within a month). Tune on training only.
3. **Market blend at 5–10 minutes left.** The market still wins there (held-out 600 s: 0.19759 vs 0.19940).
   The v1.5.0 self-learner already blends the mid live, so first measure the learner's `a, b, c` in the
   harness (a walk-forward refit) rather than adding a second blend.

---

## 2026-12-14 17:00: separate volatility scale near the close (ADOPTED)

This branch builds on the unmerged 14:00 branch (which carries 07:00, 12:00 and 13:00). All 105 tests pass.
The baseline reproduced exactly: held-out Brier 0.10900, LL 0.33381 (30 days, `--variant current`).

**Change.** New `Config.vol_multiplier_short = 0.85` (`model.horizon_vol_scale`). With 2 minutes or less
left, the volatility is multiplied by 0.85 on top of `vol_multiplier`. Between 5 and 2 minutes left, it ramps
linearly from 1.0 to 0.85, so the price doesn't jump at a boundary. With 5+ minutes left, nothing changes.
`1.0` = off. The bot applies it in `evaluate_once`, so entries, exits (the 0.7×–1.6× scenario band is applied on top)
and snapshots all use it. Backtest variant for the old model: `--variant noshort`. It's not in the Settings page.

**Tuning (training split only, 31,904 evaluations).** The training Brier/LL were 0.10520 / 0.32278 at 1.0,
0.10506 / 0.32207 at 0.9, **0.10503 / 0.32197 at 0.85** (best), 0.10503 / 0.32206 at 0.8 and 0.10506 / 0.32240 at 0.75.
All four coins improved on training. The result is the same if basis_bps is 1.0 instead of 2.0 (best: 0.85–0.9), so it isn't
just standing in for the feed-noise term.

**Cross-check on the user's own paper snapshots** (`bot.db`, 192 settled rounds, live sigma including the
5-second vol; read-only). These use rows with 60–120 s left (806 rows), shown as Brier / LL:
0.06374 / 0.21460 → 0.06205 / 0.20589. Rows with 120–300 s left: 0.10916 / 0.34538 → 0.10850 / 0.34188. The direction is the same whether
the recorded sigma is taken as-is or divided by the old 1.15. This is a small, correlated sample, so it's supporting evidence only.

**Held-out (13,680 evaluations), before → after:**

| | before (no near-close scale) | after (0.85) |
|---|---|---|
| Brier | 0.10900 | **0.10875** |
| Log loss | 0.33381 | **0.33275** |
| ECE (all buckets pooled) | **0.0055** | 0.0073 |
| 600 s left: Brier / LL / ECE | 0.19940 / 0.58432 / 0.017 | unchanged |
| 300 s left | 0.13414 / 0.41241 / 0.017 | unchanged |
| 120 s left | 0.07118 / 0.23179 / 0.018 | **0.07086 / 0.23099 / 0.011** |
| 60 s left | 0.03128 / 0.10671 / 0.020 | **0.03061 / 0.10328 / 0.012** |
| BTC Brier / LL | .10834 / .33287 | .10796 / .33173 |
| ETH | .10278 / .31745 | .10250 / .31560 |
| SOL | .11214 / .34474 | .11206 / .34505 |
| XRP | .11273 / .34017 | .11250 / .33862 |

- Calibration error fell in both affected buckets (120 s: 0.018 → 0.011; 60 s: 0.020 → 0.012) and is unchanged elsewhere.
  The pooled ECE rose only because the per-bucket errors no longer offset each other when pooled. No single bucket got worse.
- Bootstrap over markets (2,000 resamples): Brier improved in 100% of them and LL in 99.8%. It also held in both halves of the held-out period
  (Brier 0.10761 → 0.10732 and 0.11038 → 0.11017).
- Per coin: Brier improved for all four. Log loss improved for BTC, ETH and XRP. SOL's log loss is 0.0003 worse, which is noise.
- On rows with a two-sided Kalshi quote, at 120 s and 60 s left the model's Brier went 0.08144 → 0.08107 and 0.05836 → 0.05712. The market
  scores 0.07930 and 0.05453 on those same rows.

**Risk note for the user.** In the last 2 minutes the model is now a bit more confident, so it may find a 4¢ edge
slightly more often in that window (`skip_last_s = 20` still blocks the final 20 s). Bet sizes, limits, Kelly
fraction and `min_edge` are unchanged. Set `vol_multiplier_short` to 1.0 to turn this off.

**Next ideas, ranked**
1. **Market blend at 5–10 minutes left.** This is the largest remaining gap (held-out 600 s: model 0.19940 vs market
   0.19759; 300 s: 0.13414 vs 0.13240). First run a walk-forward refit of the v1.5.0 self-learner's `a, b, c` in the harness, to measure what the bot
   already does live before adding anything.
2. **A faster-adapting feed gap**: an EW mean (half-life ~50 rounds) instead of the 100-round flat mean. The gap drifted
   from −1.5 bps to 0 within the month, and the flat mean lags it.
3. **Vol scale at 5–10 minutes.** On training, 600 s preferred about 1.05. This would be a mirror image of today's change,
   for example a linear ramp in tau. Try it only together with idea 1, since the market blend may absorb it.

---

## 2026-12-14 18:00: blend the model with the market price (ADOPTED)

This branch builds on the unmerged 17:00 branch (which carries 07:00, 12:00, 13:00 and 14:00). All 116 tests pass.
The baseline reproduced exactly: held-out Brier 0.10875, LL 0.33275 (30 days, `--variant current` before this change;
now `--variant noblend`).

**1. Measured first: what the v1.5.0 self-learner does (idea #1 from 17:00).** New in the harness:
`simulate_learner` (`--learner`) replays `learner.py` walk-forward over all 30 days, without lookahead: each round
is scored before its result is learned, refit after every 15-minute window, 7-day half-life, ridge 10, and the
same "proven better with 95% confidence over the last 400 rounds" switch. Its numpy fit matches `learner.fit`
to 1e-6 (tested). Held-out, before today's change:

| | Brier | LL |
|---|---|---|
| raw model | 0.10875 | 0.33275 |
| learner as live (gated) | 0.10851 | 0.33177 |
| learner always on | 0.10755 | 0.32805 |

The learner helps, but its safety switch kept it off for about 70% of quoted held-out rows, so live it delivers
only about a fifth of the available gain. The learned weights (b ≈ 0.35–0.38 on the model, c ≈ 0.69–0.72 on the
market mid) say the market mid carries most of the information with 5–10 minutes left. Caveat: these three rows
were printed on held-out while measuring; nothing was tuned on them.

**2. Change.** New `Config.market_blend_model = 0.22`, `market_blend_mid = 0.79` (`model.market_blend`):
`p = sigmoid(0.22·logit(p_model) + 0.79·logit(mid))`, only when the book is two-sided. It is the bot's
fallback whenever the self-learner isn't active (`Learner.adjust(..., fallback)`), and is used always if
`self_learn` is off. Entries, exits (each volatility scenario is blended) and snapshots all use it; `p_raw` is
still the pure model, so the learner keeps learning on the same input. `(1.0, 0.0)` = off. Backtest variants:
`--variant noblend` (before) and `--variant blend`.

**Fit (training split only, 27,448 quoted rows).** Logistic regression without an intercept (with one: a = −0.03,
negligible). The fit is stable: per time bucket b = 0.17–0.27, c = 0.75–0.86; per half of the training period
(0.27, 0.74) and (0.17, 0.84); per coin c = 0.68–0.96 (XRP leans most on the market).

**Held-out (13,680 evaluations), before → after:**

| | before (no blend) | after (blend 0.22 / 0.79) |
|---|---|---|
| Brier | 0.10875 | **0.10715** |
| Log loss | 0.33275 | **0.32665** |
| ECE (pooled) | **0.0073** | 0.0086 |
| 600 s left: Brier / LL / ECE | 0.19940 / 0.58432 / 0.017 | **0.19771 / 0.57866 / 0.013** |
| 300 s left | 0.13414 / 0.41241 / **0.017** | **0.13255 / 0.40655** / 0.025 |
| 120 s left | 0.07086 / 0.23099 / **0.011** | **0.06937 / 0.22382** / 0.012 |
| 60 s left | 0.03061 / 0.10328 / 0.012 | **0.02896 / 0.09755 / 0.009** |
| BTC Brier / LL | .10796 / .33173 | .10698 / .32775 |
| ETH | .10250 / .31560 | .10225 / .31282 |
| SOL | .11206 / .34505 | .10979 / .33672 |
| XRP | .11250 / .33862 | .10958 / .32930 |
| market alone, quoted rows (Brier / LL) | 0.12567 / 0.38240 | (model on same rows: 0.12757 / 0.39029 → 0.12569 / 0.38312) |

- Every coin and every time bucket improves on both Brier and LL. It holds in both halves of the held-out period
  (Brier 0.10732 → 0.10627 and 0.11017 → 0.10803).
- Bootstrap over 15-minute windows (1,000 resamples): Brier −0.0016 (95% CI −0.0023 … −0.0009) and LL −0.0061
  (−0.0083 … −0.0040), improved in 100% of resamples.
- Calibration: the 300 s bucket's ECE rose 0.017 → 0.025, but the bootstrap CI of that change is −0.006 … +0.014
  (the ECE itself has a bootstrap SD of ~0.005), so it's within noise; 600 s and 60 s got better. The blend
  inherits the market's own calibration at 300 s (it's within 0.0002 Brier of the market on quoted rows).
- **As live (self-learner gated, with the blend as its fallback):** held-out 0.10851 / 0.33177 → **0.10734 / 0.32739**.
- **Cross-check on the user's own paper snapshots** (`bot.db`, read-only; 13,780 rows, 192 rounds, live model with the
  5-second vol): Brier 0.16606 → 0.16567, LL 0.4927 → 0.4920 overall. Better with < 5 and > 10 minutes left,
  worse with 5–10 minutes left (0.17301 → 0.17545). Small, correlated sample, but the same direction overall.
  Note the user's live learner (192 rounds, not yet active) has c = 0.11, much lower than the backtest's 0.7:
  the live model, with fresh ticks and 5-second vol, may need less of the market than the no-key backtest model.

**What this means for trading (please read).** The bot now trusts the market price much more. Its probability moves
only about a fifth as far from the market as before, so it will see a 4¢ edge **far less often: expect many fewer
trades**, and fewer early sells. That's less aggressive, not more; bet sizes, limits, Kelly fraction and `min_edge`
are unchanged. If you'd rather keep the old behaviour, set `market_blend_model = 1.0` and `market_blend_mid = 0.0`.
Better-calibrated probabilities don't automatically mean more profit: watch practice mode.

**Next ideas, ranked**
1. **Make the self-learner start from the blend.** Today the learner's ridge pulls towards "no correction" (raw model)
   and its switch compares it with the raw model; now the fallback is the blend, so the learner can switch on while
   being worse than the blend (as-live 0.10734 vs blend alone 0.10715). Set its prior to (0, 0.22, 0.79) and compare
   against the blend. Needs a reset or migration of `learner_rounds`, since stored scores are against the raw model.
2. **Check the blend on live-model data as it accumulates.** The 0.79 market weight was fitted on the no-key
   backtest model; the live learner's c = 0.11 hints the live model may deserve more weight. Refit on `bot.db`
   snapshots once there are ~1,000 rounds, or let idea 1 do it automatically.
3. **Horizon-dependent blend** (training only): with a √(τ/900) interaction the learner weights the market a bit more
   early and the model more late; on held-out it was only 0.10741 → 0.10734 in the walk-forward test, so low priority.

---

## 2026-12-14 19:00: learner starting from the blend, measured in the harness only (bot NOT changed; run cut short by usage limit)

`simulate_learner` got two new options: `prior` (where the correction starts and what the ridge pulls towards) and
`judge_vs_fallback` (the correction must beat the static blend, not the raw model, before it is used). This is
harness-only; `learner.py` is unchanged. Walk-forward, no tuning (the prior is the 18:00 training-split fit).
Note: this run's data window ends at run time (`load(30)`), not 2026-12-14 00:00 UTC, so numbers differ from the 18:00 entry.

| held-out (13,680) | Brier | LL | ECE |
|---|---|---|---|
| blend alone | 0.10896 | 0.33165 | 0.0081 |
| learner as live today (prior raw, judged vs raw) | 0.10915 | 0.33239 | 0.0107 |
| **learner with prior = blend, judged vs blend** | **0.10898** | **0.33157** | **0.0083** |
| prior = blend, judged vs raw | 0.10915 | 0.33248 | 0.0100 |

- Versus today's as-live learner, the new version is better in every time bucket (600/300/120/60 s Brier
  .19551/.13754/.07176/.03178 → .19534/.13728/.07163/.03168) and on every coin (BTC equal), and ECE improves in every bucket.
- The comparison that matters is judging against the blend. Changing only the prior doesn't help.
- Versus the blend alone it's a wash (Brier +0.00002, LL −0.00008). The gate switched on for only 2,140 rows.
  So the gain comes from the learner no longer making things *worse* than the blend.

**Not yet adopted:** this needs a `learner.py` change and tests. The change: a `prior` taken from
`Config.market_blend_*`, and the evidence measured as `learned − base`, with a new `base` column in
`learner_rounds` that is backfilled from the snapshots and recomputed whenever the prior changes.

**Next ideas, ranked**
1. Implement the change above in `learner.py` (+ tests). The expected held-out effect as live is
   Brier 0.10915 → 0.10898, LL 0.33239 → 0.33157.
2. Pin the harness end date (e.g. `--end 2026-12-14`) so runs are comparable across entries.
3. Refit the blend weights on live `bot.db` snapshots once ~1,000 rounds exist.

---

## 2026-12-14 22:00: self-learner starts from the market blend and must beat it (ADOPTED)

This branch builds on the unmerged 19:00 branch (which carries every earlier run). All 123 tests pass.
This is idea #1 from 19:00, now in the bot itself.

**Change.** In `learner.py`, the correction `sigmoid(a + b·logit(model) + c·logit(mid))` now starts at the
static market blend (`prior = (0, market_blend_model, market_blend_mid)`), and its ridge pulls towards it.
It's switched on only when it beats **the blend** on unseen rounds (95%, clustered by window). Before, it was
judged against the raw model, so it could switch on while being worse than the blend the bot would otherwise use.
- New `Config.learner_prior_blend = True` (`learner.prior_for(cfg)`). `False` = v1.5.0 behaviour.
- `learner_rounds` gets a `base` column (the score of the prior on that round), and there's a new
  `learner_meta` table that stores which prior the bases belong to. Existing v1.5.0 databases are upgraded
  automatically. On the first update after the upgrade, or after any later change of blend weights, every
  round's base is recomputed from the snapshots, and the fit restarts from the new prior. Until that is done,
  the learner can't switch on. Old `learned` scores are kept, because they are still honest out-of-sample scores.
- App page and log messages now say "the model blended with the market price" instead of "the raw model".
- Harness: `--end YYYY-MM-DD` pins the data window (idea #2 from 19:00). `--learner` now prints the blend alone, the
  v1.5 learner, the new learner, and both learners always on.

**Held-out (30 days to 2026-12-14 00:00 UTC, `--days 30 --end 2026-12-14 --learner`; 13,680 evaluations),
as live (gated, falling back to the blend):**

| | v1.5 learner (prior raw, vs raw) | new (prior blend, vs blend) | blend alone, for reference |
|---|---|---|---|
| Brier | 0.10734 | **0.10718** | 0.10715 |
| Log loss | 0.32739 | **0.32666** | 0.32665 |
| ECE | 0.0109 | **0.0092** | 0.0086 |
| 600 s left: Brier / LL / ECE | 0.19798 / 0.57971 / 0.016 | **0.19779 / 0.57910 / 0.015** | 0.19771 / 0.57866 / 0.013 |
| 300 s left | 0.13277 / 0.40717 / 0.026 | **0.13259 / 0.40649 / 0.024** | 0.13255 / 0.40655 / 0.025 |
| 120 s left | 0.06958 / 0.22495 / 0.013 | **0.06940 / 0.22370 / 0.012** | 0.06937 / 0.22382 / 0.012 |
| 60 s left | 0.02902 / 0.09772 / 0.010 | **0.02894 / 0.09737 / 0.009** | 0.02896 / 0.09755 / 0.009 |
| BTC Brier / LL | .10718 / .32842 | .10711 / .32815 | |
| ETH | .10227 / .31296 | .10218 / .31247 | |
| SOL | .11000 / .33799 | .10976 / .33645 | |
| XRP | .10989 / .33019 | .10967 / .32958 | |

- Every time bucket and every coin improves on both Brier and LL, and calibration error falls in every bucket.
- Bootstrap over 15-minute windows (2,000 resamples): Brier −0.00016 (95% CI −0.00031 … +0.0000002), improved in
  97% of resamples; LL −0.00072 (CI −0.00141 … −0.00009), improved in 99%. It holds in both halves of the held-out
  period (Brier −0.00004 / −0.00027).
- Nothing was tuned: the prior is the 18:00 training-split fit, and the learner's settings are unchanged.
- Versus the blend alone, it's a wash. The gain comes from the learner no longer switching on when it's *worse* than
  the blend. Switching the gate off ("always on") is worse for both priors (0.10755 / 0.10747), so the gate matters.
- **Your own paper data** (`bot.db`, 192 rounds, replayed on a copy; the original wasn't touched): out-of-sample
  learner score 0.16464 (v1.5) → 0.16365 (new), against a blend of 0.16293 and a raw model of 0.16349. Both
  learners stay off, which is correct. The upgrade path (rescoring an existing database) worked on the copy.

**What this means for trading.** Usually nothing visible. The bot keeps using the blend unless the learner clearly
beats it. Bet sizes, limits, Kelly fraction and `min_edge` are unchanged. The bot might take slightly different trades,
because it no longer swaps the blend for a worse correction. On the app's Self-learning card, the learner's "% more
accurate" now compares against the blend, so the numbers can look smaller than before.

**Observation.** In the walk-forward fit with the blend prior, the learner pushed `b` (the model's weight) to its
lower bound of 0.2, with c ≈ 0.94. The no-key model may deserve even less weight with 5–10 minutes left.
Your live data shows a lean towards DOWN (a ≈ −0.25 to −0.28 over 192 rounds; not significant yet).

**Next ideas, ranked**
1. **Horizon-dependent blend weights** (fitted on training only): the market dominates at 600 s, and the model matters
   more at 60 s. Try `w_mid(τ)` with a √(τ/900) interaction, or two weight pairs (τ > 120 s / ≤ 120 s). The learner
   hitting b = 0.2 suggests the single pair is a compromise.
2. **A faster-adapting feed gap** (EW mean, half-life ~50 rounds, instead of a flat 100-round mean). The gap drifted
   −1.5 → 0 bps during the month. Tune on training only.
3. **Refit the blend on live `bot.db` snapshots** once there are ~1,000 rounds. The live model includes the 5-second vol
   and fresh ticks, so it may deserve more weight than the no-key backtest model. With this change, the learner will do
   that automatically, and safely, if it's true.

---

## 2026-12-14 23:00: time-dependent blend and a faster-adapting feed gap (NEITHER ADOPTED)

This branch builds on the unmerged 22:00 branch (which carries every earlier run). All 125 tests pass.
The baseline reproduced exactly: held-out Brier 0.10715, LL 0.32665, ECE 0.0086
(`--days 30 --end 2026-12-14 --variant current`).

**1. Blend weights that depend on time left (idea #1 from 22:00): REJECTED on training, held-out not used.**
Logistic fits per time bucket on the training split (27,448 quoted rows), shown as (model weight, market weight):
600 s (0.18, 0.78), 300 s (0.17, 0.83), 120 s (0.27, 0.75), 60 s (0.20, 0.86). There's no trend with time left.
Forms with a √(τ/900) or linear-in-τ interaction, 5-fold time-blocked cross-validation on training:
LL 0.36922 (single pair) → 0.36918, Brier 0.12053 → 0.12051. This is noise, so it wasn't implemented in the bot.
The learner hitting b = 0.2 at 22:00 isn't a horizon effect.

**2. A faster-adapting feed gap (idea #2 from 22:00): tested, NOT ADOPTED (off by default).**
New `Config.basis_halflife` (0 = off, the default). When > 0, the learned Coinbase-vs-index gap is an exponentially
weighted mean of the last `basis_window` settlements (weight 0.5^(age/half-life)), instead of a plain mean.
The sd stays a plain one. `ledger.gap_mean` is shared by the bot (`basis_stats`) and the harness
(`Series1m.learned_bias`), so the two can't drift apart. Backtest variant: `--variant gaphl10`.

Training grid (window {100, 200, 400} × half-life {0, 10, 25, 50, 100, 200}): totally flat, Brier 0.10360–0.10362.
Best was window 100, half-life 10: Brier 0.10362 → 0.10360, LL 0.31732 → 0.31727, but ECE 0.0083 → 0.0088.
Why it's flat: since the 18:00 market blend, the model gets only ~0.22 of the weight wherever there's a quote,
so a ~1 bps spot correction barely moves the blended probability.

**Held-out (13,680 evaluations), scored once, before → after (half-life 10):**

| | before | half-life 10 |
|---|---|---|
| Brier | **0.10715** | 0.10718 |
| Log loss | **0.32665** | 0.32669 |
| ECE | 0.0086 | **0.0081** |
| 600 s left: Brier / LL / ECE | **0.19771 / 0.57866** / 0.013 | 0.19775 / 0.57873 / **0.011** |
| 300 s left | **0.13255 / 0.40655** / 0.025 | 0.13257 / 0.40657 / **0.024** |
| 120 s left | **0.06937 / 0.22382 / 0.012** | 0.06939 / 0.22385 / 0.012 |
| 60 s left | **0.02896 / 0.09755** / 0.009 | 0.02900 / 0.09762 / 0.009 |
| BTC / ETH / SOL / XRP Brier | .10698 / .10225 / .10979 / .10958 | .10704 / .10243 / .10978 / .10945 |

Brier improved in only 24% of bootstrap resamples (over 15-minute windows). **Verdict: rejected.** Both Brier and LL got
slightly worse. The code stays in place, switched off.

**3. Side check (training only): one-sided Kalshi books near the close.** At 60 s and 120 s left, 4,456 training
rows have only a bid or only an ask, so the blend doesn't apply. The model's Brier there is 0.00000: these rounds are
already decided, so the quote has nothing to add. Not worth pursuing.

**Your own data.** `bot.db` (read-only) still has 196 rounds of snapshots and only 13 feed-gap records. That's
too few to refit anything on.

**Takeaway.** With the market blend in place, the 5- and 10-minute buckets are essentially the market's own forecast.
Changes to the model's spot or volatility move held-out scores by ≤ 0.00005 there. What's left is mostly the
model-only near-close rows and the blend's form.

**Next ideas, ranked**
1. **Smaller feed-noise term near the close** (`basis_bps` by horizon). At 14:00, training preferred `basis_bps` → 0 at
   60 s and 120 s (overall training Brier 0.10520 → 0.10507, before the blend). Near the close the model still
   carries the most weight. It's one parameter, fit on training. Note that live, after ~10 rounds, the learned sd replaces
   `basis_bps`, so check the effect on the learned-sd path too.
2. **Refit the blend on live data** when `bot.db` has ~1,000 rounds. At about 96 rounds a day of paper trading, that's
   roughly 8–9 more days. The self-learner (22:00) will do this safely by itself, so this is mainly a check.
3. **Kalshi microprice instead of the mid** in the blend (weight the bid and ask by their sizes, or use the last trade).
   This needs order book depth history, which the public candlesticks don't have. First check whether the `trades`
   endpoint gives enough coverage at 5–10 minutes left.

---

## 2026-12-16 22:00: forward test on unseen rounds + four ideas rejected on training (model NOT changed)

This branch builds on the unmerged 2026-12-14 23:00 branch (which carries every earlier run). All 127 tests pass.
The baseline reproduced exactly: held-out Brier 0.10715, LL 0.32665, ECE 0.0086
(`--days 30 --end 2026-12-14 --variant current`).

**1. Four model ideas, all rejected on the training split (held-out not used).**
- **Smaller feed-noise term near the close** (idea #1 from 23:00). Joint grid `basis_bps` {0 … 3} × `vol_multiplier_short`
  {0.8 … 1.0} on rows with ≤ 120 s left: Brier 0.04885 (current 2.0 / 0.85) vs best 0.04883; LL 0.15976 → 0.15966 at
  `basis_bps` 0. That's ≤ 0.0001, noise. Also, the Coinbase-vs-settlement gap's spread on training is 2.1–2.5 bps per coin,
  so 2.0 is about right; live, the learned sd replaces it after ~10 rounds anyway. Not implemented.
- **EWMA half-life** (`ewma_lambda` {0.85, 0.9, 0.94, 0.97, 0.98, 0.99} × lookback {90, 240}): flat. Best overall Brier
  0.10360 (λ 0.98) vs 0.10362 now; near-close LL is best at 0.94/0.9. Keep 0.94.
- **Time-of-day volatility seasonality.** Volatility clearly varies by hour (13–15 UTC runs ~2–2.5× the daily mean, 8–11 UTC
  ~0.5×), but the EWMA already tracks it. A seasonal forecast factor (fitted on one half of training, scored on the
  other, both ways) didn't help in either direction: Brier 0.10345 → 0.10345 and 0.10378 → 0.10382–0.10401. Rejected.
- **Using more of Kalshi's book in the blend** (idea #3 from 23:00, as far as public data allows). The 1-minute candlesticks
  include the last trade price, so I tried adding it to the blend, using it instead of the mid, and letting the weights depend
  on the bid-ask spread. 5-fold time-blocked cross-validation on the 27,448 quoted training rows, as LL:
  current blend 0.36918; + last trade 0.36919; last trade instead of the mid 0.36946; spread-dependent weights 0.36897–0.36912
  (Brier −0.00003). That's too small to be worth an extra setting. Order-book sizes (for a real microprice) aren't in the
  public history.

**2. Forward test: the model on rounds that nobody has tuned on (new harness option).**
Every setting so far was fitted on data to 2026-12-14 00:00 UTC. New `--since YYYY-MM-DD`: score only rounds closing on or
after that date, all of them out-of-sample, with no train/held-out split. Earlier rounds still feed the learned feed gap.
`--compare` scores several variants side by side. Command:
`python -m tools.backtest --days 33 --end 2026-12-17 --since 2026-12-14 --compare current noblend noshort v1.4.2`
(3 new days: 1,156 rounds, 4,624 evaluations).

| forward, 2026-12-14 → 12-17 | Brier | LL | ECE |
|---|---|---|---|
| **current (blend + near-close vol 0.85)** | **0.09872** | 0.30590 | 0.0167 |
| without the market blend (`noblend`) | 0.10026 | 0.31255 | 0.0169 |
| without the near-close vol scale (`noshort`) | 0.09872 | **0.30582** | 0.0167 |
| 1.15 vol and normal tails, with the blend (`v1.4.2`) | 0.09880 | 0.30623 | 0.0185 |

| current, by time left | Brier / LL / ECE | market alone (Brier / LL) |
|---|---|---|
| 600 s | 0.17633 / 0.52572 / 0.034 | 0.17629 / 0.52552 |
| 300 s | 0.12196 / 0.37958 / 0.034 | 0.12184 / 0.37826 |
| 120 s | 0.06343 / 0.21115 / 0.024 | 0.07242 / 0.23597 (quoted rows only) |
| 60 s | 0.03316 / 0.10714 / 0.012 | 0.06415 / 0.20530 (quoted rows only) |

Per coin, current Brier: BTC .09833, ETH .08796, SOL .11058, XRP .09801.

- **The market blend holds up on new data.** It improved Brier by 0.0015 and LL by 0.0067, about the same as on the held-out
  period. It helped 3 of 4 coins on Brier (BTC slightly worse: .09750 → .09833, LL .30215 → .30405) and every time bucket.
- **The Dec-14 volatility recalibration (1.15 → 1.0, t-tails) holds:** LL 0.30623 → 0.30590, ECE 0.0185 → 0.0167.
- **The near-close vol scale (0.85) was neutral on new data:** Brier equal, LL +0.00008, and calibration at 120 s
  slightly worse (0.021 → 0.024). That's within noise for 3 days, so it stays on. If it keeps coming out neutral, it's a
  candidate to remove.
- **With 5–10 minutes left, the blend is still a hair worse than the market alone** (600 s: +0.00004 Brier; 300 s: +0.00012).
  It was the same on the 30-day held-out. The model adds nothing there that Kalshi's price doesn't already have.
- Calibration was looser in these 3 days (ECE 0.034 at 5–10 min, for the market as well). Rounds priced around 60–70% went UP
  only ~61% of the time. It's a short, correlated window, so nothing was refitted on it.

**Your own data.** The `bot.db` in the app's data folder was read in read-only mode. It still has 192 settled rounds of
snapshots and 13 feed-gap records, the same as on Dec 14, so the bot hasn't paper-traded since. There's nothing new to refit on.

**What this means for trading.** No change. The bot's model and settings are exactly as on the 2026-12-14 23:00 branch.

**Next ideas, ranked**
1. **Market-only at 5–10 minutes left**, i.e. blend weights (0, 1) when τ ≥ 300 s. The model loses to the market there on
   held-out (by ~0.0001) and on forward data, but the 23:00 cross-validation on training said per-horizon weights are noise.
   Re-test with `--since` once a week or more of forward data has accumulated, instead of refitting on training.
2. **Re-check the near-close vol scale on forward data** (`--compare current noshort`) after ~2 weeks. Remove it if it's
   still neutral, since fewer parameters is better.
3. **Refit the blend on live `bot.db` snapshots** once paper trading resumes and ~1,000 rounds exist. The self-learner already
   does this safely, so this is a check. (The bot needs to be running in paper mode for this to make progress.)

---

## 2026-12-16 23:00: candle-range (Parkinson) volatility (NOT ADOPTED, off by default)

This branch builds on the unmerged 2026-12-16 22:00 branch. All 131 tests pass (4 new). The baseline reproduced exactly:
held-out Brier 0.10715, LL 0.32665, ECE 0.0086 (`--days 30 --end 2026-12-14 --variant current`).

**Idea** (queued on the very first run, never tested until now). The volatility estimate uses only each 1-minute candle's
close. A candle's high and low use every trade in the minute, and the Parkinson estimate ln(high/low)² / (4 ln 2) is
a much less noisy measure of that minute's variance than one squared return. New `Config.vol_range_weight` (0 = off, the
default): each minute's variance fed to the EWMA becomes (1 − w)·r² + w·Parkinson. The code is shared by the bot
(`spot.minute_variances` / `ewma_sigma`, `VolEstimator` passes the candles' highs and lows it already downloads) and the
harness (`Series1m.set_ranges`, from the same cached Coinbase candles, no new downloads). Backtest variant: `--variant range50`.

**Training grid** (w {0, .25, .5, .75, 1} × `vol_multiplier` {0.9 … 1.1}, held-out not used): flat.
- Blended forecast (what the bot uses): best w = 0 at every vol scale; e.g. at vm 1.0, LL 0.31732 (w 0) → 0.31733 (.25)
  → 0.31734 (.5) → 0.31739 (1.0).
- Model alone (no market blend): a tiny gain, LL 0.32197 → 0.32172 (w .75, vm 1.05). The blend gives the model only ~0.22
  of the weight, so this barely reaches the final forecast.

**Held-out, scored once with a pre-chosen w = 0.5 (vm unchanged), before → after:**

| | before | w = 0.5 |
|---|---|---|
| Brier | 0.10715 | **0.10714** |
| Log loss | 0.32665 | **0.32654** |
| ECE | 0.0086 | **0.0085** |
| 600 s left: Brier / LL / ECE | 0.19771 / 0.57866 / 0.0128 | **0.19765 / 0.57836 / 0.0127** |
| 300 s left | **0.13255 / 0.40655** / 0.0254 | 0.13257 / 0.40660 / **0.0251** |
| 120 s left | **0.06937** / 0.22382 / 0.0117 | 0.06938 / **0.22371 / 0.0115** |
| 60 s left | 0.02896 / 0.09755 / 0.0091 | 0.02896 / **0.09748 / 0.0090** |
| BTC / ETH / SOL / XRP Brier | .10698 / .10225 / .10979 / .10958 | .10696 / .10226 / .10975 / .10959 |

Bootstrap over the 855 held-out 15-minute windows: w = 0.5 better in 75% of resamples on Brier, 94% on LL.
Forward test (rounds 2026-12-14 → 12-17, nobody tuned on them): Brier 0.09872 → 0.09869, LL 0.30590 → 0.30573, but ECE
0.0167 → 0.0171 (600 s: 0.034 → 0.037; 300 s: 0.034 → 0.036).

**Verdict: not adopted.** Held-out Brier and LL both technically improved, but the Brier gain (0.00001) is noise, training
said slightly worse, ETH and XRP got marginally worse, and calibration with 5–10 minutes left loosened on the new days.
The log-loss gain is the one consistent signal (held-out and forward), so it's worth a re-check on more forward data.
Also note that live, the bot maxes this candle volatility with 5-second realized volatility, which would dilute the effect
further. The code stays in place, switched off.

**Your own data.** `bot.db` (read-only): still 196 rounds of snapshots and 13 feed-gap records. No new paper trading since
Dec 14, so nothing to refit on.

**What this means for trading.** No change. Defaults and risk settings are exactly as on the 2026-12-16 22:00 branch.

**Next ideas, ranked**
1. **Re-test on a week or more of forward data** (`--since 2026-12-14 --compare current noshort range50`) together with the
   two earlier forward checks: market-only at 5–10 minutes left, and removing the near-close vol scale. One forward run can
   settle all three. Adopt `range50` only if forward LL still improves and calibration doesn't loosen.
2. **Refit the market blend jointly with a model change.** The blend weights (0.22 / 0.79) were fitted with the close-only
   model; any vol change is judged against weights tuned for the old one. A small 5-fold time-blocked refit on training for
   `range50` would show whether the model-alone gain (LL −0.00025) survives once the blend adapts.
3. **Paper-trade to grow `bot.db`.** Every remaining question (live 5-second vol, learner, blend on the live model) needs
   live snapshots, and there have been none since Dec 14. That's for you to start; at ~96 rounds a day, ~1,000 rounds
   takes about 9 days.

---

## 2026-12-17 00:00: refit the market blend together with candle-range volatility (NOT ADOPTED; model unchanged)

This branch builds on the unmerged 2026-12-16 23:00 branch. All 134 tests pass (3 new). The baseline reproduced exactly:
held-out Brier 0.10715, LL 0.32665, ECE 0.0086 (`--days 30 --end 2026-12-14 --variant current`).

**Idea** (queued idea #2 from 23:00). `range50` was judged with blend weights (0.22 / 0.79) fitted for the close-only model.
New harness option `--refit-blend VARIANT ...` refits the static blend (`fit_blend`: least log loss, exact
`model.market_blend` form, no intercept) on the training split for each variant, then scores the held-out split with those
weights. The refit of `current` gives 0.218 / 0.790, which reproduces the shipped 0.22 / 0.79 and checks the fitter.

**Training, 5-fold time-blocked CV (blend refit in each fold; held-out not used)**: completely flat.
`vol_range_weight` 0 / .25 / .5 / .75 / 1 → CV Brier 0.10369 at all five, LL 0.31766 → 0.31768 (w 0 best).
As the range share grows, the blend gives the model *less* weight (0.218 → 0.200), so the blend absorbs the model-alone gain.

**Held-out, scored once, before (current, shipped blend) → after (range50 + its refit blend 0.213 / 0.790):**

| | before | after |
|---|---|---|
| Brier | 0.10715 | 0.10713 |
| Log loss | 0.32665 | 0.32654 |
| ECE | **0.0086** | 0.0089 |
| 600 s: Brier / LL / ECE | 0.19771 / 0.57866 / 0.0128 | 0.19764 / 0.57831 / 0.0111 |
| 300 s | 0.13255 / 0.40655 / **0.0254** | 0.13254 / 0.40655 / 0.0257 |
| 120 s | 0.06937 / 0.22382 / 0.0117 | 0.06937 / 0.22369 / 0.0118 |
| 60 s | **0.02896 / 0.09755 / 0.0091** | 0.02898 / 0.09760 / 0.0094 |
| BTC / ETH / SOL / XRP Brier | .10698 / **.10225** / .10979 / .10958 | .10696 / .10228 / .10973 / .10955 |

(`current` with its own refit blend: 0.10715 / 0.32665, identical to shipped.)

**Verdict: not adopted, and `range50` can be dropped from the queue.** Brier and LL both edge down on held-out, but by less
than noise (0.00002 Brier). Overall calibration and calibration at 300 s and 60 s got slightly worse, ETH got worse, and
training CV with the blend refit shows no gain at all. The code stays off (`vol_range_weight = 0`).

**Side note from this run.** On held-out rows with a Kalshi quote, the blend is still behind the market alone on log loss
(0.38312 vs 0.38240), entirely at 600 s and 300 s. This is the same signal as queued idea #1 from 22:00.

**Your own data.** `bot.db` (read-only): still 196 rounds of snapshots and 13 feed-gap records. No paper trading since Dec 14.

**What this means for trading.** No change. Defaults and risk settings are exactly as on the 2026-12-16 23:00 branch.

**Next ideas, ranked**
1. **Forward re-test after ≥ 1 week of new rounds (from ~2026-12-21)**:
   `--since 2026-12-14 --compare current noshort`, plus a market-only-at-τ ≥ 300 s variant. Hourly runs before then
   add almost no new data. Running it sooner would just re-score the same 3 days.
2. **Per-horizon blend with shrinkage toward the shared weights**: `--refit-blend` per τ bucket, with a ridge toward
   (0.22, 0.79). It is cheap now that `fit_blend` exists. 23:00 CV said unshrunk per-horizon weights are noise, so only adopt
   it if CV and forward data agree.
3. **Paper-trade to grow `bot.db`** (your call). The live-only pieces (5-second vol, learner, live blend) can't be checked
   until ~1,000 live rounds exist (~9 days at 96 rounds/day).

---

## 2026-12-19 11:00: lean against the last 15 minutes inside the market blend (NOT ADOPTED; off by default)

This branch builds on the unmerged 2026-12-17 00:00 branch. All 138 tests pass (4 new). The baseline reproduced exactly:
held-out Brier 0.10715, LL 0.32665, ECE 0.0086 (`--days 30 --end 2026-12-14 --variant current`).

**Idea (new, not in the queue): short-horizon momentum / mean reversion.** This idea had never been tested. The spot
gets a drift mu = k · (log return over the last L minutes) / L, applied over the time that drives the settlement
average (`model.reversion_spot`).

**Training only (held-out not used):**
- Applied to the raw model, mean reversion makes it *worse* (L 15, k −0.5: Brier 0.10503 → 0.10725), and momentum (k > 0)
  is worse too. So the coin price itself shows no usable drift.
- Inside the market blend, it *helps*: k −0.5, L 15 gives Brier 0.10362 → 0.10340, LL 0.31732 → 0.31682, ECE 0.0083 → 0.0072.
  Read: Kalshi's price slightly overreacts to the last ~15 minutes of movement, and the drifted model lets the blend lean
  against that. Most of the gain is at 600 s left.
- So it's implemented only where the blend applies (two-sided book). Elsewhere the raw model is unchanged.
  New settings: `Config.blend_reversion` (k, 0 = off), `blend_reversion_min` (15). The bot reads the price 15 minutes
  ago from its per-second feed history (`SpotState.price_at`). Backtest variant: `rev50`; it's also in `--grid`.
- Grid L {10, 15, 20, 30} × k {−0.25 … −1.5}, 5-fold time-blocked CV with the blend refit in every fold:
  CV Brier 0.10369 → 0.10351 and LL 0.31766 → 0.31703 at L 15, k −0.5 (k −0.75 is equal). L 10 and 20 give about half
  of that. Per coin on training, BTC, ETH and XRP improve, and SOL is slightly worse (.10219 → .10227).

**Held-out, scored once, before (current) → after (rev50, blend weights unchanged 0.22 / 0.79):**

| | before | after |
|---|---|---|
| Brier | 0.10715 | **0.10701** |
| Log loss | 0.32665 | **0.32636** |
| ECE | 0.0086 | **0.0080** |
| 600 s: Brier / LL / ECE | 0.19771 / 0.57866 / **0.0128** | **0.19715 / 0.57749** / 0.0153 |
| 300 s | **0.13255 / 0.40655** / 0.0254 | 0.13256 / 0.40662 / **0.0226** |
| 120 s | 0.06937 / 0.22382 / 0.0117 | **0.06935 / 0.22375 / 0.0108** |
| 60 s | 0.02896 / **0.09755** / 0.0091 | 0.02896 / 0.09758 / 0.0091 |
| BTC / ETH / SOL / XRP Brier | **.10698** / .10225 / .10979 / .10958 | .10699 / **.10215 / .10956 / .10931** |
| quoted rows vs market alone (LL) | 0.38312 vs 0.38240 | 0.38279 vs 0.38240 |

Bootstrap over the 855 held-out windows: rev50 is better in 79% of resamples on Brier and 74% on LL. The 600 s ECE
change is noise (median +0.0005, 90% interval −0.0095 … +0.0098). At 600 s the blend now beats the market alone
(Brier 0.19715 vs 0.19759), which no earlier change had managed. By the letter of the adoption rule, this passes.

**Forward test (rounds 2026-12-14 → 12-19, nobody tuned on them; 473 rounds per coin, 7,568 evaluations):**
`python -m tools.backtest --days 35 --end 2026-12-19 --since 2026-12-14 --compare current rev50`

| forward | Brier | LL | ECE | 600 s Brier / LL / ECE |
|---|---|---|---|---|
| current | **0.09729** | **0.30282** | **0.0148** | **0.17719 / 0.52800 / 0.026** |
| rev50 | 0.09735 | 0.30319 | 0.0174 | 0.17760 / 0.52976 / 0.037 |

On the new days it is slightly worse: BTC and XRP got worse, ETH and SOL a hair better. Calibration with 10 minutes left
loosened clearly (0.026 → 0.037). On these days the current blend already beats the market alone at 600 s
(Brier 0.17719 vs 0.17751); rev50 falls behind it (0.17760).

**Verdict: not adopted.** Held-out (Nov 21 – Dec 14) says yes, but the newest 5 days say no, with looser calibration at the
horizon where the effect lives. A market-overreaction effect like this can come and go with the market makers' behaviour,
so it needs more forward data before it trades real decisions. The code stays in place, switched off (`blend_reversion = 0`).

**Your own data.** `bot.db` (`%LOCALAPPDATA%\KalshiBot\data`, read-only): still 196 rounds of snapshots, 13 feed-gap
records, last snapshot 2026-12-14 17:01 UTC. No paper trading since then.

**What this means for trading.** No change. Defaults and risk settings are exactly as on the 2026-12-17 00:00 branch.

**Next ideas, ranked**
1. **Forward re-test after ≥ 2 weeks of new rounds (from ~2026-12-28)**: `--since 2026-12-14 --compare current rev50 noshort`.
   Adopt `rev50` only if forward Brier, LL *and* 600 s calibration all improve. Also try k −0.25 (half strength)
   there, decided by CV on everything before Dec 14, not by the forward result.
2. **Reversion as a blend feature instead of a model drift**: add `z = 15-min return / (σ·√900)` as a third term in the
   blend's logit, fitted with `fit_blend`. It's one coefficient, fitted together with the blend weights rather than
   on top of them, so it should be more stable across regimes.
3. **Paper-trade to grow `bot.db`** (your call). The live-only pieces (5-second vol, learner, live blend) still can't be
   checked until ~1,000 live rounds exist.

---

## 2026-12-19 12:00: 15-minute return as a third blend term (NOT ADOPTED; harness only)

This branch builds on the unmerged 2026-12-19 11:00 branch (main is many runs behind). 139 tests pass (1 new). Baseline reproduced:
held-out Brier 0.10715, LL 0.32665, ECE 0.0086 (`--days 30 --end 2026-12-14`).

**Idea (queued #2 from 11:00).** Instead of a drift inside the model, fit `sigmoid(a·logit(model) + b·logit(mid) + c·z)` on the training
split, where z = past-15-minute return / (σ·√900). New harness flag: `--zfeature` (add `--since` for the forward test).
Fitted on training: a 0.270, b 0.780, **c −0.176** (the market overreacts to the last 15 minutes; same signal as rev50).

| | 2-term blend (current) | 3-term with z |
|---|---|---|
| held-out Brier / LL / ECE | 0.10715 / 0.32665 / **0.0086** | **0.10704 / 0.32632** / 0.0096 |
| held-out 600 s Brier / ECE | 0.19771 / **0.0128** | **0.19708** / 0.0184 |
| held-out 300 s Brier | **0.13255** | 0.13281 |
| forward Dec 14-19 Brier / LL / ECE | 0.09729 / 0.30282 / 0.0148 | **0.09723 / 0.30274** / 0.0149 |
| forward 600 s Brier / LL / ECE | **0.17719 / 0.52800 / 0.026** | 0.17728 / 0.52867 / 0.034 |

**Verdict: not adopted.** Gains are about 0.0001 Brier, calibration is worse at 600 s on both splits and at 300 s held-out. Same
pattern as rev50: the effect is real on older data and fades on the newest days. No bot code changed; defaults and risk settings unchanged.

**Your own data.** No paper trading since 2026-12-14, so `bot.db` is unchanged.

**Next ideas, ranked**
1. Forward re-test of `rev50` and `--zfeature` after ≥ 2 weeks of new rounds (from ~2026-12-28). Adopt only if forward Brier, LL and 600 s calibration all improve.
2. Per-horizon blend with ridge shrinkage toward (0.22, 0.79); adopt only if CV and forward agree.
3. Paper-trade to grow `bot.db` (your call), so live-only pieces can be checked.

---

## 2026-12-19 13:00: faster test suite (software only; model unchanged)

Builds on the unmerged 2026-12-19 12:00 branch (main is many runs behind). No model idea was ready: the last two runs rejected
every candidate (all gains ~0.0001 Brier and fading on the newest days), and the queued forward re-test needs ≥ 2 weeks of new
rounds (from ~2026-12-28). No new settled rounds exist since the 12:00 run, so re-running the backtest would repeat the same numbers.
Held-out metrics are therefore unchanged: Brier 0.10715, LL 0.32665, ECE 0.0086 (`--days 30 --end 2026-12-14`).

**What changed.** `tests/test_learner.py`'s `simulate()` helper committed (and fsynced) once per snapshot, so four learner tests took
25-30 s each. It now sets `PRAGMA synchronous=OFF` on the test database only. Whole suite: 121 s → 44 s, same 139 tests, all pass.
No bot code, defaults or risk settings changed.

**Your own data.** `bot.db` unchanged since 2026-12-14 (no paper trading since).

**Next ideas, ranked**
1. Forward re-test of `rev50` and `--zfeature` after ≥ 2 weeks of new rounds (from ~2026-12-28); adopt only if forward Brier, LL and 600 s calibration all improve.
2. Per-horizon blend with ridge shrinkage toward (0.22, 0.79); adopt only if CV and forward agree.
3. Paper-trade to grow `bot.db` (your call) so live-only pieces (5-second vol, learner) can be checked.
