"""Auto-update from the private GitHub repo's Releases, using this PC's saved GitHub sign-in.

No key is stored in the app. When an update check runs, the app asks Git for the
github.com sign-in it already saved (`git credential fill`, never interactive), uses it
for that one request, and keeps it only in memory.

Install: download the new .exe next to the running one, check its size and SHA-256
against what GitHub reports, rename the running .exe to KalshiBot.old.exe (Windows
allows renaming a running program, not overwriting it), move the new one into place and
restart. The old file is deleted on the next start.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import sys
import threading
import time

import requests

from . import __version__

log = logging.getLogger("bot")

REPO = "trevorhough802/kalshi-15m-bot"
DEFAULT_API = f"https://api.github.com/repos/{REPO}"
# Test-only: point the updater at a local stand-in for GitHub (no sign-in is sent to it)
API = os.environ.get("KALSHIBOT_UPDATE_API") or DEFAULT_API
ASSET_NAME = "KalshiBot.exe"
CHECK_EVERY_S = 6 * 3600
NO_WINDOW = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW


def parse_version(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", v or "")
    return tuple(int(n) for n in nums[:3]) if nums else (0,)


def is_newer(tag: str, current: str = __version__) -> bool:
    return parse_version(tag) > parse_version(current)


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def saved_github_token() -> str | None:
    """The github.com password/token Git has saved on this PC, or None. Never prompts."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never",
           "GIT_ASKPASS": "", "SSH_ASKPASS": ""}
    try:
        out = subprocess.run(["git", "credential", "fill"],
                             input="protocol=https\nhost=github.com\n\n", capture_output=True,
                             text=True, timeout=15, env=env, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip() or None
    return None


class Updater:
    """Thread-safe update state for the app window."""

    def __init__(self, exe_path: str | None = None, token_fn=saved_github_token,
                 session: requests.Session | None = None):
        self.exe = exe_path or (sys.executable if frozen() else None)
        self.token_fn = token_fn
        self.http = session or requests.Session()
        self.lock = threading.Lock()
        self.status = "idle"        # idle | checking | current | available | downloading | ready | error | disabled
        self.message = ""
        self.latest: dict | None = None
        self.progress = 0.0
        self.last_check = 0.0
        self.new_path: str | None = None

    # ------------------------------------------------------------------ state
    def view(self) -> dict:
        with self.lock:
            lt = self.latest or {}
            return {"current": __version__, "status": self.status, "message": self.message,
                    "version": lt.get("version"), "notes": (lt.get("notes") or "")[:1500],
                    "progress": round(self.progress, 3), "last_check": self.last_check,
                    "can_install": self.exe is not None}

    def _set(self, status: str, message: str = "") -> None:
        with self.lock:
            self.status, self.message = status, message

    # ------------------------------------------------------------------ steps
    def _headers(self, token: str | None, accept: str = "application/vnd.github+json") -> dict:
        h = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "KalshiBot-updater"}
        if token:
            h["Authorization"] = f"Bearer {token}"
        return h

    def check(self) -> dict:
        """Look for a newer release. Safe to call from any thread."""
        self._set("checking")
        self.last_check = time.time()
        token = self.token_fn() if API == DEFAULT_API else None
        if not token and API == DEFAULT_API:
            self._set("error", "This PC isn't signed in to GitHub, so updates can't be checked. "
                               "Sign in once with Git (any push or clone) and it will work.")
            return self.view()
        try:
            r = self.http.get(f"{API}/releases/latest", headers=self._headers(token), timeout=15)
        except requests.RequestException:
            self._set("error", "Couldn't reach GitHub. Will try again later.")
            return self.view()
        if r.status_code in (401, 403):
            self._set("error", "GitHub didn't accept this PC's saved sign-in (it may have expired). "
                               "Sign in to GitHub with Git again to re-enable updates.")
            return self.view()
        if r.status_code == 404:
            self._set("current", "No releases published yet.")
            return self.view()
        if r.status_code >= 400:
            self._set("error", f"GitHub returned an error ({r.status_code}).")
            return self.view()
        rel = r.json()
        asset = next((a for a in rel.get("assets", []) if a.get("name") == ASSET_NAME), None)
        tag = rel.get("tag_name", "")
        with self.lock:
            self.latest = {"version": tag.lstrip("v"), "notes": rel.get("body") or "",
                           "asset": asset}
        if not is_newer(tag) or asset is None:
            self._set("current", f"You have the latest version ({__version__}).")
        elif self.status != "ready":
            self._set("available", f"Version {tag.lstrip('v')} is available.")
        return self.view()

    def download(self) -> bool:
        """Download and verify the new .exe next to the running one."""
        if self.exe is None:
            self._set("error", "Updates install only in the KalshiBot.exe app, not when running from source.")
            return False
        with self.lock:
            asset = (self.latest or {}).get("asset")
        if not asset:
            return False
        token = self.token_fn() if API == DEFAULT_API else None
        dest = os.path.join(os.path.dirname(self.exe), "KalshiBot.new.exe")
        part = dest + ".part"
        self._set("downloading", "Downloading the update...")
        self.progress = 0.0
        try:
            with self.http.get(f"{API}/releases/assets/{asset['id']}",
                               headers=self._headers(token, "application/octet-stream"),
                               stream=True, timeout=30) as r:
                r.raise_for_status()
                total = int(asset.get("size") or r.headers.get("Content-Length") or 0)
                h, got = hashlib.sha256(), 0
                with open(part, "wb") as f:
                    for chunk in r.iter_content(256 * 1024):
                        f.write(chunk)
                        h.update(chunk)
                        got += len(chunk)
                        if total:
                            self.progress = got / total
        except (requests.RequestException, OSError) as e:
            self._set("error", f"Download failed ({type(e).__name__}). Will try again later.")
            _remove(part)
            return False
        want = str(asset.get("digest") or "")
        if (asset.get("size") and got != int(asset["size"])) or \
                (want.startswith("sha256:") and want[7:].lower() != h.hexdigest()):
            self._set("error", "The downloaded update didn't match GitHub's checksum, so it was discarded.")
            _remove(part)
            return False
        os.replace(part, dest)
        self.new_path = dest
        with self.lock:
            v = (self.latest or {}).get("version")
        self._set("ready", f"Version {v} is ready to install.")
        return True

    def install(self) -> str:
        """Swap the new .exe in. Returns the path to start. The caller restarts the app."""
        if not (self.exe and self.new_path and os.path.exists(self.new_path)):
            raise RuntimeError("No downloaded update to install.")
        old = os.path.join(os.path.dirname(self.exe), "KalshiBot.old.exe")
        _remove(old)
        os.replace(self.exe, old)              # renaming a running .exe is allowed on Windows
        try:
            os.replace(self.new_path, self.exe)
        except OSError:
            os.replace(old, self.exe)          # put the original back
            raise
        log.warning("Updated to version %s; restarting.", (self.latest or {}).get("version"))
        return self.exe


def cleanup_old(exe: str | None = None) -> None:
    """Delete leftovers from a previous update (KalshiBot.old.exe, partial downloads)."""
    exe = exe or (sys.executable if frozen() else None)
    if not exe:
        return
    d = os.path.dirname(exe)
    for name in ("KalshiBot.old.exe", "KalshiBot.new.exe.part"):
        p = os.path.join(d, name)
        for _ in range(10):                     # the old process may take a moment to exit
            if not os.path.exists(p) or _remove(p):
                break
            time.sleep(0.5)


def _remove(path: str) -> bool:
    try:
        if os.path.exists(path):
            os.remove(path)
        return True
    except OSError:
        return False
