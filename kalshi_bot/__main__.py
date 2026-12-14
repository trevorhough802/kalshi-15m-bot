"""Entry point.

Double-click the .exe (or run with no arguments) to open the app window. Command-line use still works:
    KalshiBot.exe run [--live --confirm-real-money] [...]
    KalshiBot.exe report
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from .bot import Bot
from .config import DEFAULT_SERIES, Config
from .ledger import Ledger

ENV_TEMPLATE = """# Kalshi bot settings. Lines starting with # are ignored.
# An API key is optional for paper trading but gives the much better feed
# (Kalshi order book + the CF Benchmarks settlement index). A read-only key is enough.
# Create one at kalshi.com -> Account -> API Keys, and save the private key file
# in this folder.

# demo or prod
KALSHI_ENV=prod
KALSHI_KEY_ID=
# Private key file name (in this folder) or full path
KALSHI_PRIVATE_KEY_PATH=
"""


def app_dir() -> str:
    """Folder holding the .exe (or the current folder when run from source)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.getcwd()


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip('"').strip("'")


def setup_logging(verbose: bool) -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(format="%(asctime)s %(levelname).1s %(message)s", datefmt="%H:%M:%S")
    root.setLevel(logging.INFO if verbose else logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="KalshiBot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the trading loop (paper by default)")
    run.add_argument("--live", action="store_true", help="send real orders")
    run.add_argument("--confirm-real-money", action="store_true",
                     help="required together with --live when KALSHI_ENV=prod")
    run.add_argument("--series", default=",".join(DEFAULT_SERIES),
                     help="comma list, e.g. KXBTC15M,KXETH15M")
    run.add_argument("--min-edge", type=float)
    run.add_argument("--kelly", type=float, dest="kelly_fraction")
    run.add_argument("--max-cost-per-market", type=float)
    run.add_argument("--max-cost-per-window", type=float)
    run.add_argument("--daily-loss-limit", type=float)
    run.add_argument("--paper-bankroll", type=float)
    run.add_argument("--db", dest="db_path")
    run.add_argument("--feed", choices=["auto", "kalshi", "coinbase"],
                     help="auto (default): Kalshi WebSocket if an API key is set, else Coinbase")
    run.add_argument("--duration", type=float, help="stop after this many seconds")
    run.add_argument("-v", "--verbose", action="store_true", help="print every evaluation")

    rep = sub.add_parser("report", help="P&L and model calibration")
    rep.add_argument("--db", default="bot.db")
    return ap


def run_command(a: argparse.Namespace) -> None:
    if a.cmd == "report":
        print(Ledger(a.db).report())
        return
    setup_logging(a.verbose)
    series = {s: DEFAULT_SERIES[s] for s in a.series.split(",") if s in DEFAULT_SERIES}
    if not series:
        raise SystemExit(f"Unknown series. Choose from {', '.join(DEFAULT_SERIES)}")
    cfg = Config.from_env(
        mode="live" if a.live else "paper", series=series, min_edge=a.min_edge,
        kelly_fraction=a.kelly_fraction, max_cost_per_market=a.max_cost_per_market,
        max_cost_per_window=a.max_cost_per_window, daily_loss_limit=a.daily_loss_limit,
        paper_bankroll=a.paper_bankroll, db_path=a.db_path, feed=a.feed)
    if cfg.mode == "live" and cfg.env == "prod" and not a.confirm_real_money:
        raise SystemExit("Refusing to trade real money without --confirm-real-money.")
    Bot(cfg).run(a.duration)


def main() -> None:
    if getattr(sys, "frozen", False) and len(sys.argv) > 1:
        # command-line use of the .exe shares the app's data folder
        from .datadir import data_dir, migrate
        home = data_dir()
        migrate(home)
        os.chdir(home)
    load_dotenv()
    if len(sys.argv) == 1:
        from .webapp import main as app_main
        app_main()
        return
    run_command(build_parser().parse_args())


if __name__ == "__main__":
    main()
