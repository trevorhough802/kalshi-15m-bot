"""Minimal Kalshi Trade API v2 client.

Auth: KALSHI-ACCESS-KEY / -TIMESTAMP (ms) / -SIGNATURE headers. The signature
covers  timestamp + METHOD + path  (path from /trade-api/v2, query stripped),
RSA-PSS/SHA-256 (salt = digest length) or Ed25519, base64-encoded.

Orders go through the V2 endpoint POST /portfolio/events/orders. Prices there
are always YES prices as fixed-point dollar strings:
    buy YES  -> side="bid", price = YES price
    buy NO   -> side="ask", price = YES price = 1 - NO price
"""
from __future__ import annotations

import base64
import time
import uuid
from urllib.parse import urlparse

from . import clock

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

BASE_URLS = {
    "prod": "https://api.elections.kalshi.com/trade-api/v2",
    "demo": "https://demo-api.kalshi.co/trade-api/v2",
}
WS_URLS = {
    "prod": "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
    "demo": "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2",
}


class KalshiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Kalshi HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


class KalshiClient:
    def __init__(self, env: str = "prod", key_id: str | None = None,
                 private_key_path: str | None = None, timeout: float = 5.0):
        self.base = BASE_URLS[env]
        self.key_id = key_id
        self.timeout = timeout
        self.session = requests.Session()
        # orders get their own connection, kept open by warm(), so they never wait behind
        # market-data requests or pay for a fresh TLS handshake
        self.order_session = requests.Session()
        self._key = None
        if private_key_path:
            with open(private_key_path, "rb") as f:
                self._key = serialization.load_pem_private_key(f.read(), password=None)
            if not isinstance(self._key, (rsa.RSAPrivateKey, ed25519.Ed25519PrivateKey)):
                raise ValueError("Private key must be RSA or Ed25519")

    @property
    def authenticated(self) -> bool:
        return bool(self.key_id and self._key)

    # ---------------------------------------------------------------- signing
    def _sign(self, msg: bytes) -> str:
        if isinstance(self._key, ed25519.Ed25519PrivateKey):
            sig = self._key.sign(msg)
        else:
            sig = self._key.sign(
                msg,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                            salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256(),
            )
        return base64.b64encode(sig).decode()

    def _headers(self, method: str, url: str) -> dict:
        if not self.authenticated:
            return {}
        ts = str(int(clock.now() * 1000))
        path = urlparse(url).path  # includes /trade-api/v2, excludes query
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": self._sign((ts + method.upper() + path).encode()),
        }

    @property
    def ws_url(self) -> str:
        return WS_URLS["demo" if "demo" in self.base else "prod"]

    def ws_headers(self) -> dict:
        """Handshake headers; the signed path is /trade-api/ws/v2."""
        return self._headers("GET", self.ws_url)

    def sync_clock(self) -> float:
        """Measure the PC-vs-Kalshi clock offset; signatures and round timing use it."""
        return clock.sync(self.session, self.base + "/exchange/status", timeout=self.timeout)

    def _request(self, method: str, path: str, *, params=None, json=None, auth=False,
                 session: requests.Session | None = None):
        url = self.base + path
        headers = self._headers(method, url) if auth else {}
        sess = session or self.session
        resynced = False
        for attempt in range(3):
            r = sess.request(method, url, params=params, json=json,
                             headers=headers, timeout=self.timeout)
            if r.status_code == 429 and attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                if auth:
                    headers = self._headers(method, url)
                continue
            if auth and r.status_code == 401 and "timestamp" in r.text and not resynced:
                self.sync_clock()             # PC clock drifted: re-measure and sign again
                resynced = True
                headers = self._headers(method, url)
                continue
            break
        if r.status_code >= 400:
            raise KalshiError(r.status_code, r.text)
        return r.json() if r.content else {}

    # ------------------------------------------------------------ market data
    def open_markets(self, series_ticker: str) -> list[dict]:
        data = self._request("GET", "/markets",
                             params={"series_ticker": series_ticker, "status": "open", "limit": 20})
        return data.get("markets", [])

    def market(self, ticker: str) -> dict:
        return self._request("GET", f"/markets/{ticker}")["market"]

    # -------------------------------------------------------------- portfolio
    def balance_dollars(self) -> float:
        data = self._request("GET", "/portfolio/balance", auth=True)
        if "balance_dollars" in data:
            return float(data["balance_dollars"])
        return data["balance"] / 100.0

    def warm(self) -> None:
        """Cheap request on the order connection so it stays open."""
        self.order_session.get(self.base + "/exchange/status", timeout=self.timeout)

    def create_order(self, ticker: str, buy_yes: bool, count: int, yes_price: float,
                     time_in_force: str = "immediate_or_cancel", reduce_only: bool = False) -> dict:
        """buy_yes=True sends a YES bid, False a YES ask.

        Exits: sell YES = ask at the YES bid; sell NO = bid at the YES ask (Kalshi nets it
        against the NO position). reduce_only makes sure an exit can never open a new position.
        """
        body = {
            "ticker": ticker,
            "client_order_id": f"bot15m-{uuid.uuid4().hex[:24]}",
            "side": "bid" if buy_yes else "ask",
            "count": str(int(count)),
            "price": f"{yes_price:.4f}",
            "time_in_force": time_in_force,
            "self_trade_prevention_type": "taker_at_cross",
            "cancel_order_on_pause": True,
        }
        if reduce_only:
            body["reduce_only"] = True
        return self._request("POST", "/portfolio/events/orders", json=body, auth=True,
                             session=self.order_session)
