"""Where the app keeps its data: one fixed folder per Windows user.

Settings, the imported key, bet history (bot.db), the log and the STOP file live in
%LOCALAPPDATA%\\KalshiBot\\data, not next to KalshiBot.exe. So moving the .exe,
downloading a new version to another folder, or auto-updating never loses them.

Older versions kept these files next to the .exe. migrate() copies them over once
(it never deletes the originals).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import sys

log = logging.getLogger("bot")

FILES = ("settings.json", "bot.db", ".env")
KEY_FILE = "kalshi_private_key.pem"


def data_dir() -> str:
    base = os.environ.get("KALSHIBOT_HOME") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "KalshiBot", "data")
    os.makedirs(base, exist_ok=True)
    return base


def legacy_dirs() -> list[str]:
    """Folders where older versions may have left settings: next to the .exe, and the usual
    places people run downloaded programs from."""
    home = os.path.expanduser("~")
    dirs = []
    if getattr(sys, "frozen", False):
        dirs.append(os.path.dirname(sys.executable))
    dirs += [os.path.join(home, d) for d in ("Downloads", "Desktop", "Documents")]
    out = []
    for d in dirs:
        d = os.path.normcase(os.path.abspath(d))
        if d not in out and os.path.isdir(d):
            out.append(d)
    return out


def _trades(db: str) -> int:
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            return con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        return -1


def migrate(dest: str | None = None, sources: list[str] | None = None) -> list[str]:
    """Copy settings, key and bet history from an older version's folder, once.

    Settings and key: from the folder whose settings.json is newest (the setup you used
    last). Bet history: the bot.db with the most bets. Returns a list of what was copied.
    """
    dest = dest or data_dir()
    if os.path.exists(os.path.join(dest, "settings.json")):
        return []                                   # already set up here
    sources = [s for s in (sources if sources is not None else legacy_dirs())
               if os.path.normcase(os.path.abspath(s)) != os.path.normcase(os.path.abspath(dest))]
    with_settings = [s for s in sources if os.path.isfile(os.path.join(s, "settings.json"))]
    copied = []
    if with_settings:
        src = max(with_settings, key=lambda s: os.path.getmtime(os.path.join(s, "settings.json")))
        try:
            with open(os.path.join(src, "settings.json"), encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, ValueError):
            s = None
        if isinstance(s, dict):
            key = s.get("key_path") or ""
            if key and not os.path.isabs(key):
                key = os.path.join(src, key)
            if key and os.path.isfile(key):
                shutil.copy2(key, os.path.join(dest, KEY_FILE))
                s["key_path"] = os.path.join(dest, KEY_FILE)
                copied.append("API key")
            elif key:
                s["key_path"] = ""                  # the key file is gone; ask to import again
            with open(os.path.join(dest, "settings.json"), "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)
            copied.append("settings")
            env = os.path.join(src, ".env")
            if os.path.isfile(env):
                shutil.copy2(env, os.path.join(dest, ".env"))
    dbs = [os.path.join(s, "bot.db") for s in sources if os.path.isfile(os.path.join(s, "bot.db"))]
    if dbs and not os.path.exists(os.path.join(dest, "bot.db")):
        best = max(dbs, key=_trades)
        if _trades(best) >= 0:
            shutil.copy2(best, os.path.join(dest, "bot.db"))
            copied.append(f"bet history ({_trades(best)} bets)")
    return copied
