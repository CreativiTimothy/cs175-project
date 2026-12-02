"""A small client for the Alpaca market-data REST API.

We talk to the API with plain HTTP requests instead of the alpaca-py package
because we need fine control over three things:
  1. Rate limiting: the free plan allows 200 requests per minute.
  2. Pagination: one response holds at most 10,000 bars (across all symbols in
     the request), and a `next_page_token` points to the rest.
  3. Bad symbols: if one symbol in a batch is invalid, Alpaca rejects the whole
     request, so we drop that symbol and retry.

Each request takes about one second to answer, so one request at a time only
reaches ~50 requests per minute. The downloader therefore runs a few requests
in parallel threads; the client is thread-safe and the shared rate limiter
keeps the total under the plan's limit.
"""

import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

from stockai.config import PROJECT_ROOT

DATA_URL = "https://data.alpaca.markets"
TRADING_URL = "https://paper-api.alpaca.markets"

# Free-plan SIP data must be at least 15 minutes old.
SIP_DELAY = timedelta(minutes=16)


def default_end_time():
    """The newest timestamp we are allowed to request on the free plan."""
    return datetime.now(timezone.utc) - SIP_DELAY


def to_rfc3339(value):
    """Format a date/time the way the API expects (UTC, ending in Z)."""
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


class AlpacaClient:
    def __init__(self, feed="sip", requests_per_minute=190, parallel=1):
        load_dotenv(PROJECT_ROOT / ".env")
        key = os.getenv("ALPACA_API_KEY")
        secret = os.getenv("ALPACA_SECRET_KEY")
        if not key or not secret or key == "replace_me":
            raise SystemExit(
                "Alpaca keys not found. Copy .env.example to .env and paste your "
                "ALPACA_API_KEY and ALPACA_SECRET_KEY (see docs/SETUP_AND_RUN.md)."
            )
        self.feed = feed
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._local = threading.local()          # one HTTP session per thread
        self._lock = threading.Lock()
        self.min_interval = 60.0 / requests_per_minute
        self.next_slot = 0.0                     # earliest time the next request may start
        self.request_count = 0
        self.parallel = parallel                 # how many requests the downloader may run at once

    @property
    def session(self):
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(self._headers)
        return self._local.session

    def _wait_for_slot(self):
        """Rate limiter shared by all threads: requests start at least
        min_interval seconds apart."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self.next_slot)
            self.next_slot = start + self.min_interval
            self.request_count += 1
        if start > now:
            time.sleep(start - now)

    def _get(self, url, params):
        """GET with rate limiting and retries for temporary failures."""
        for attempt in range(8):
            self._wait_for_slot()
            try:
                response = self.session.get(url, params=params, timeout=90)
            except requests.RequestException as error:
                print(f"  network error ({error}); retrying")
                time.sleep(2 ** attempt)
                continue

            if response.status_code == 429:  # too many requests
                time.sleep(float(response.headers.get("Retry-After", 10)))
                continue
            if response.status_code >= 500:  # server hiccup
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 403 and self.feed == "sip" and "recent" not in response.text:
                raise SystemExit(
                    "Alpaca refused SIP data (403). Set alpaca.feed to 'iex' in the "
                    f"config file if your plan does not include SIP history. Details: {response.text[:200]}"
                )
            if response.status_code != 200:
                raise AlpacaError(response.status_code, response.text)
            return response.json()
        raise RuntimeError(f"Request kept failing: {url} {params}")

    def list_assets(self):
        """Every US equity Alpaca knows about, active and delisted."""
        assets = self._get(f"{TRADING_URL}/v2/assets", {"asset_class": "us_equity"})
        return pd.DataFrame(assets)

    def get_bars(self, symbols, timeframe, start, end=None, adjustment="all"):
        """Download bars for many symbols, following every next_page_token.

        timeframe: Alpaca format such as '1Day' or '30Min'.
        adjustment: 'raw' (actual traded prices) or 'all' (adjusted for splits
                    and dividends, so returns across a split are correct).
        Returns a DataFrame with one row per bar.
        """
        symbols = list(symbols)
        columns = {"symbol": [], "t": [], "o": [], "h": [], "l": [], "c": [], "v": [], "vw": [], "n": []}
        while symbols:
            params = {
                "symbols": ",".join(symbols),
                "timeframe": timeframe,
                "start": to_rfc3339(start),
                "end": to_rfc3339(end or default_end_time()),
                "adjustment": adjustment,
                "feed": self.feed,
                "limit": 10000,
                "sort": "asc",
            }
            try:
                self._collect_pages(f"{DATA_URL}/v2/stocks/bars", params, columns)
                break
            except AlpacaError as error:
                bad = error.invalid_symbol()
                if bad and bad in symbols:
                    # Alpaca rejects the whole request for one bad ticker: drop it and retry.
                    symbols.remove(bad)
                    for values in columns.values():
                        values.clear()
                    continue
                raise

        frame = pd.DataFrame(columns).rename(
            columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close",
                     "v": "volume", "vw": "vwap", "n": "trades"}
        )
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame

    def _collect_pages(self, url, params, columns):
        token = None
        while True:
            if token:
                params["page_token"] = token
            payload = self._get(url, params)
            for symbol, bars in (payload.get("bars") or {}).items():
                for bar in bars:
                    columns["symbol"].append(symbol)
                    for key in ("t", "o", "h", "l", "c", "v", "vw", "n"):
                        columns[key].append(bar.get(key))
            token = payload.get("next_page_token")
            if not token:
                return

    def iter_news(self, start, end=None, page_callback=None):
        """Yield pages (lists) of news articles between start and end, oldest first."""
        params = {
            "start": to_rfc3339(start),
            "end": to_rfc3339(end or datetime.now(timezone.utc)),
            "limit": 50,
            "sort": "asc",
            "include_content": "false",
        }
        token = None
        while True:
            if token:
                params["page_token"] = token
            payload = self._get(f"{DATA_URL}/v1beta1/news", params)
            yield payload.get("news", [])
            token = payload.get("next_page_token")
            if not token:
                return


class AlpacaError(Exception):
    def __init__(self, status, text):
        super().__init__(f"Alpaca error {status}: {text[:300]}")
        self.status = status
        self.text = text

    def invalid_symbol(self):
        match = re.search(r"invalid symbol: ([A-Za-z0-9.\-/]+)", self.text)
        return match.group(1) if match else None
