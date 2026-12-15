# Kalshi 15-minute crypto bot (spot-price edge)

Trades Kalshi's 15-minute "price up in next 15 mins?" markets
(`KXBTC15M`, `KXETH15M`, `KXSOL15M`, `KXXRP15M`). **Paper mode is the default.**

## How it works

Each market settles YES if the 60-second average of the CF Benchmarks RTI before
close is at least the 60-second average before open (`floor_strike`).

The bot is event-driven on `asyncio`. Every feed update (and at least once a second) triggers
an evaluation of that coin, capped at 10 per second:

1. Market data streams over WebSockets (`feeds.py`). There are two modes:
   - **With a Kalshi API key (recommended):** one Kalshi WebSocket carries the live order
     book (`orderbook_delta`), the **CF Benchmarks index the market settles on** at 5 Hz
     (`cfbenchmarks_value_5hz`), and the exchange's running settlement-minute average
     (`cfbenchmarks_value`). The model then prices the real settlement index, with no
     Coinbase proxy and no guessed basis. Any key works, including a read-only one.
   - **Without a key:** spot comes from the Coinbase WebSocket and Kalshi quotes from REST once
     a second. Kalshi's WebSocket requires authentication even for public data.
2. REST is used only for window discovery, settlement and orders. Volatility is EWMA of
   Coinbase 1-minute candles, refreshed every minute.
3. Model `P(YES)`: driftless diffusion to close, with the settlement-minute averaging
   handled exactly. In the last minute it uses the part of the average already observed.
   It also includes a basis-noise term for the spot source vs. the index (`model.py`).
4. Compute the edge for both sides after the quadratic taker fee
   (`0.07·P·(1−P)` per contract). Take the better side if the edge is at least `min_edge`.
5. Size with fractional Kelly, capped by the risk limits. Send an immediate-or-cancel
   limit order at the ask, then hold to settlement.
6. Every 30 s, save a model vs. market snapshot. These snapshots feed the calibration report.

Orders use Kalshi's V2 endpoint `POST /portfolio/events/orders`. The legacy
`/portfolio/orders` now returns 410. Buying NO is sent as `side=ask` at the YES bid.

## Windows app (no Python needed)

`dist\KalshiBot.exe` is a single self-contained file. Copy it into any folder and double-click it.
It opens its own app window (an Edge "app mode" window, with no browser bars) that has:

- **Overview**: live cards for each coin, showing the countdown ring, price vs. target, the bot's chance vs.
  the market's, your position, and a plain-English line explaining every decision.
- **My Bets**: every bet, with filters for open, won and lost bets.
- **Is It Working?**: a clear verdict on whether the bot is beating the market.
- **Settings**: grouped like iOS Settings. You can import your API key file, choose coins with switches,
  pick a risk level (Cautious, Balanced or Aggressive), and open Advanced settings.
- **Help** and **Activity**, a detailed log for experienced users.

Light and dark mode follow Windows. Closing the window stops the bot. Practice, Demo and Real
Money bets are kept separate. `settings.json`, `bot.db`, `app.log` and the imported key file are
kept in `%LOCALAPPDATA%\KalshiBot\data`, so moving the .exe or updating it never loses them.
Settings from versions before 1.2.1, which were kept next to the .exe, are copied there
automatically the first time. The app updates itself from this repo's Releases. To ship an
update, bump `__version__` in `kalshi_bot/__init__.py` and push to `main`: GitHub Actions
builds and publishes the release.

The app's local server only listens on 127.0.0.1 and requires a random per-launch token, so other
web pages can't control it. The speed is the same as the Python version.

To rebuild after changing the code: `powershell -ExecutionPolicy Bypass -File build.ps1`.
The command-line interface (`python -m kalshi_bot run ...`) still works from source.

## Setup (running from source)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

If importing `cryptography` fails on Windows with "filename or extension is too
long", create the venv at a shorter path, e.g. `C:\venvs\kalshi`.

## Paper trading

Works without an account (Coinbase spot). For the much better index feed, create a
**read-only** Kalshi API key and put it in `.env` (see below). Paper mode never places orders.

```powershell
.venv\Scripts\python -m kalshi_bot run -v
```

Use `--feed kalshi` or `--feed coinbase` to force a feed, and `--duration 600` to stop after 10 minutes.

```powershell
.venv\Scripts\python -m kalshi_bot report
```

`report` prints P&L, the model's expected P&L on the same trades, and Brier scores
for model vs. Kalshi mid, bucketed by time left. **If the model isn't beating the
market's Brier score over a few hundred windows, there is no edge. Don't go live.**

## Live trading

1. Create an API key at kalshi.com → Account → API Keys and save the private key file.
2. Copy `.env.example` to `.env` and fill in `KALSHI_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH`.
   Start with `KALSHI_ENV=demo`.
3. On demo: `python -m kalshi_bot run --live`
4. On prod: set `KALSHI_ENV=prod` and run `python -m kalshi_bot run --live --confirm-real-money`.

**Kill switch:** create a file named `STOP` in the working folder. Delete it to resume.

## Risk limits (defaults in `config.py`; most are CLI flags)

| Setting | Default |
|---|---|
| `min_edge` | 0.04 (4¢/contract after fees) |
| `kelly_fraction` | 0.25 |
| `max_cost_per_market` | $25 |
| `max_cost_per_window` | $60 across all coins |
| `daily_loss_limit` | $50 realized (UTC day) |
| `max_entries_per_market` / cooldown | 3 / 20 s |
| no trading | first 60 s (strike forming), last 20 s |
| price band | 5¢–95¢, spread ≤ 6¢ |

## Self-learning

While the app runs, `kalshi_bot/learner.py` fits a 3-number correction on top of the price model,
`p = sigmoid(a + b*logit(p_model) + c*logit(market_mid))`, from the bot's own settled rounds
(recent rounds weigh more; 7-day half-life). It is refitted within seconds of every result.

Each finished round is first scored with the correction as it was *before* that result was known,
then added to the training data, so the evidence is out-of-sample. When the learner isn't in use, the
bot uses a fixed blend of the model with the market mid, fitted on 30 days of public history
(`market_blend_model = 0.22`, `market_blend_mid = 0.79`; set them to 1.0 and 0.0 for the raw
model). The correction starts from that blend (its ridge pulls towards it), and the bot only uses it
once, over the latest 400 such rounds (at least 50), it beats the blend with 95% confidence
(clustered by 15-minute window); if it stops beating the blend, the bot goes back to the blend.
`learner_prior_blend = False` restores the v1.5.0 behaviour (start from, and beat, the raw model).
When the blend weights change, every learned round is rescored against the new blend before the
learner may switch on. Turn the learner off in Settings (`self_learn`); the fixed blend then always applies. Practice and Real Money learn
together; Demo learns separately. Snapshots store both `p_raw` (model) and `p_model` (used).

## Early exits

The bot can sell a bet before the round ends. There's no profit target to set. A contract you
hold is worth its chance of winning, so the bot compares two numbers on every price update:

- **Sell now:** the best bid for your side, minus Kalshi's fee.
- **Keep:** the model's win probability, recomputed under a range of volatility and price-feed
  assumptions (0.7× to 1.6× volatility, up to 2× feed noise). The bot uses the most optimistic
  of these.

It sells only when selling beats even the most optimistic value of keeping. That makes every exit
a better expected outcome than holding, and keeps it from selling winners just because the model
is slightly unsure. This rule both locks in gains when the market overshoots, and gets out of a
bet the market values above the model. Exits are reduce-only orders, so they can never open a new
position. You can turn exits off in Settings → Trading.

## How the old limitations are handled

- **Coinbase vs. the settlement index (no-key mode):** after every round, the bot compares its
  Coinbase average for the final minute with Kalshi's official settlement value. It learns the
  typical gap and its spread for each coin, then removes the gap and sizes its uncertainty from
  real data. It leans on the learned values more as more rounds come in. With an API key the bot
  streams the index itself, which is still the best option.
- **Order speed:** orders use their own HTTPS connection, which a ping keeps open every 10
  seconds. So an order never waits behind market-data requests or a new TLS handshake. Each fill
  logs its round trip. Orders still go over REST (Kalshi has no WebSocket orders). Running the
  bot near Kalshi (AWS us-east-1) is the remaining speed-up.
- **Paper fills:** a practice order now waits one order round trip, then fills against the book
  as it is at that moment. It fills only at the limit price or better, and only 75% of the shown
  size. If the price moved, there's no fill, just like a real IOC order.
- **Volatility:** the model uses the higher of the candle EWMA and live 5-second realized
  volatility from the last 5 minutes. A sudden 10-second move of 6+ standard deviations pauses new
  bets for 2 minutes. New bets also pause around scheduled US news, by default 08:30 ET on weekdays
  (CPI, jobs, PPI), and you can add times like 14:00 for FOMC days in Settings → Trading.
  Exits keep working during pauses.

## Remaining limitations

- No-key mode's learned gap needs a few dozen settled rounds per coin to be reliable.
- FOMC and other news on unusual dates is only caught by the jump guard unless you add the time.
- Live IOC fills can still race other traders. Compare the logged round trips with your fills.
