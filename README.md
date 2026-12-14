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
stored next to the .exe.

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

## Known limitations

- In no-key mode, Coinbase is not the RTI. The `basis_bps` setting covers the gap, but it is a guess.
  In key mode the bot streams the index itself.
- Orders still go over REST, about 85 ms per round trip from a typical home connection. Each
  live fill logs the spot-tick age and order round trip. Hosting near Kalshi (AWS us-east-1)
  cuts that further.
- Paper fills assume you get the full displayed ask size at the ask. Real IOC fills will be worse.
- It holds positions to settlement and never exits early.
- The volatility model is plain EWMA with a fixed 1.15× safety multiplier. It has no jump
  or event awareness, for example around CPI or FOMC releases.
