"""
NSE option chain fetcher and cleaner (option-chain-v3 API).

NSE retired /api/option-chain-indices. The current flow is two-stage:

  1. /api/option-chain-contract-info?type=Indices&symbol=NIFTY
       -> list of available expiry dates
  2. /api/option-chain-v3?type=Indices&symbol=NIFTY&expiry=31-Jul-2026
       -> the chain for ONE expiry

Because v3 returns a single expiry per call, fetch_surface() loops over
expiries to build a multi-expiry surface. Raw JSON is cached per
(symbol, expiry) so the rest of the pipeline works with no network.

NSE also runs a WAF that fingerprints the TLS handshake, so Python's
`requests` is rejected (stealth 404) no matter what headers are sent.
curl_cffi impersonates Chrome's TLS signature and gets through. Both the
migration to v3 AND the TLS impersonation are required -- verified by
probing the old endpoint with curl_cffi (still 404) against the new
contract-info endpoint (200).
"""

import json
import time
import numpy as np
import pandas as pd
from curl_cffi import requests as cf
from datetime import datetime
from pathlib import Path

BASE = "https://www.nseindia.com"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/130.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{BASE}/option-chain",
}

# Indian market conventions
RISK_FREE_RATE = 0.065      # ~91-day T-bill yield
DIVIDEND_YIELD = 0.012      # ~NIFTY dividend yield

EXPIRY_TIME = pd.Timedelta(hours=15, minutes=30)   # NSE options expire 15:30 IST
SECONDS_PER_YEAR = 365.0 * 24 * 3600

INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}

# curl_cffi browser profile used to defeat NSE's TLS fingerprinting.
IMPERSONATE = "chrome110"

_session = None


def get_session(refresh=False):
    """
    Browser-impersonating session, warmed up so NSE issues cookies.

    Two separate obstacles: NSE's WAF fingerprints the TLS handshake
    (so curl_cffi is required, plain requests gets a stealth 404), and
    the API needs cookies from a prior visit to the site (so the two
    warmup GETs are still required).
    """
    global _session
    if _session is not None and not refresh:
        return _session
    s = cf.Session(impersonate=IMPERSONATE)
    s.headers.update(HEADERS)
    s.get(BASE, timeout=15)
    s.get(f"{BASE}/option-chain", timeout=15)
    _session = s
    return s


def _instrument_type(symbol):
    return "Indices" if symbol.upper() in INDEX_SYMBOLS else "Equity"


def _get_json(url, retries=3):
    """GET with retries and a fresh session on failure."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            s = get_session(refresh=(attempt > 1))
            r = s.get(url, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            print(f"    attempt {attempt}/{retries} failed: {type(e).__name__}: {e}")
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"GET failed: {url}\n  {last_err}")


def fetch_expiries(symbol="NIFTY", cache_dir="cache", force=False):
    """Available expiry dates for a symbol, nearest first."""
    symbol = symbol.upper()
    path = Path(cache_dir) / f"{symbol}_expiries.json"

    if path.exists() and not force:
        expiries = json.loads(path.read_text())
    else:
        url = (f"{BASE}/api/option-chain-contract-info"
               f"?type={_instrument_type(symbol)}&symbol={symbol}")
        print(f"Fetching expiries for {symbol}")
        data = _get_json(url)
        expiries = data.get("expiryDates") or data.get("records", {}).get("expiryDates")
        if not expiries:
            raise ValueError(f"No expiryDates in contract-info response: {list(data)[:10]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(expiries))

    # keep only expiries still in the future, sorted nearest first
    today = pd.Timestamp.now().normalize()
    dated = [(e, _parse_expiry(pd.Series([e])).iloc[0]) for e in expiries]
    dated = sorted([(e, d) for e, d in dated if d >= today], key=lambda x: x[1])
    return [e for e, _ in dated]



def pick_expiry(symbol="NIFTY", min_days=21, cache_dir="cache", force=False):
    """
    Choose an expiry with enough time value for IV inversion to be stable.

    The nearest weekly (often 1-3 days out) is mostly intrinsic: time value
    collapses, vega goes to zero in the wings, and inversion is ill-conditioned
    -- NSE itself reports impliedVolatility = 0 for many such contracts.
    Defaults to the first expiry at least `min_days` away, i.e. the monthly.
    """
    expiries = fetch_expiries(symbol, cache_dir, force)
    now = pd.Timestamp.now()
    for e in expiries:
        days = (_parse_expiry(pd.Series([e])).iloc[0] - now).days
        if days >= min_days:
            print(f"Selected expiry {e} ({days} days out)")
            return e
    print(f"No expiry >= {min_days} days; falling back to furthest: {expiries[-1]}")
    return expiries[-1]


def fetch_chain(symbol="NIFTY", expiry=None, cache_dir="cache", force=False):
    """
    Fetch the option chain for ONE expiry via option-chain-v3.

    If expiry is None, uses the nearest available expiry.
    Raw JSON is cached at cache/{SYMBOL}_{EXPIRY}.json.
    """
    symbol = symbol.upper()
    if expiry is None:
        expiry = fetch_expiries(symbol, cache_dir, force)[0]

    path = Path(cache_dir) / f"{symbol}_{expiry.replace('-', '')}.json"
    if path.exists() and not force:
        print(f"Loading cached chain from {path}")
        return json.loads(path.read_text()), expiry

    url = (f"{BASE}/api/option-chain-v3"
           f"?type={_instrument_type(symbol)}&symbol={symbol}&expiry={expiry}")
    print(f"Fetching {symbol} {expiry}")
    data = _get_json(url)

    if not data.get("records", {}).get("data"):
        raise ValueError(f"Empty chain for {symbol} {expiry}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    print(f"  cached -> {path}")
    return data, expiry


def _first_key(d, *names, default=0.0):
    """Return the first present key. v3 renamed several fields."""
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


def parse_chain(raw_data):
    """
    Flatten the nested payload into a long DataFrame (one row per contract).

    option-chain-v3 renamed fields relative to the old API:
        bidprice   -> buyPrice1        askPrice  -> sellPrice1
        expiryDate -> "%d-%m-%Y" and lives inside the CE/PE dict,
                      not only on the parent item
    Both spellings are accepted so cached payloads from either API parse.
    """
    records = raw_data.get("records", {})
    rows = []
    for item in records.get("data", []):
        parent_expiry = item.get("expiryDate")
        strike = item.get("strikePrice")
        for side, opt_type in (("CE", "call"), ("PE", "put")):
            o = item.get(side)
            if not o:
                continue
            rows.append({
                "expiry": _first_key(o, "expiryDate", default=None) or parent_expiry,
                "strike": _first_key(o, "strikePrice", default=strike),
                "type": opt_type,
                "lastPrice": _first_key(o, "lastPrice"),
                "bidPrice": _first_key(o, "buyPrice1", "bidprice", "bidPrice"),
                "askPrice": _first_key(o, "sellPrice1", "askPrice"),
                "bidQty": _first_key(o, "buyQuantity1", "bidQty", default=0),
                "askQty": _first_key(o, "sellQuantity1", "askQty", default=0),
                "volume": _first_key(o, "totalTradedVolume", default=0),
                "openInterest": _first_key(o, "openInterest", default=0),
                "nse_iv": _first_key(o, "impliedVolatility"),
            })

    df = pd.DataFrame(rows)
    spot = (records.get("underlyingValue")
            or raw_data.get("underlyingValue")
            or np.nan)
    if not df.empty and pd.isna(spot):
        spot = df.get("underlyingValue", pd.Series([np.nan])).iloc[0]
    return df, float(spot)


def _parse_expiry(s):
    """Parse NSE expiry strings, accepting both v3 and legacy formats."""
    for fmt in ("%d-%m-%Y", "%d-%b-%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s, dayfirst=True)


def clean_chain(df, spot, now=None, max_spread_ratio=0.5,
                min_volume=1, min_oi=1, moneyness_cap=None):
    """Filter to tradeable contracts and add fields needed for IV inversion."""
    now = now or datetime.now()
    df = df.copy()
    n_start = len(df)

    df = df[(df["volume"] >= min_volume)
            & (df["openInterest"] >= min_oi)
            & (df["bidPrice"] > 0)]

    two_sided = (df["bidPrice"] > 0) & (df["askPrice"] > 0)
    df["midPrice"] = np.where(two_sided,
                              (df["bidPrice"] + df["askPrice"]) / 2.0,
                              df["lastPrice"])
    df["price_source"] = np.where(two_sided, "mid", "last")
    df = df[df["midPrice"] > 0]

    two_sided = two_sided.reindex(df.index, fill_value=False)
    df["spread_ratio"] = np.where(
        two_sided, (df["askPrice"] - df["bidPrice"]) / df["midPrice"], np.nan)
    df = df[df["spread_ratio"].isna() | (df["spread_ratio"] <= max_spread_ratio)]

    # v3 returns "21-07-2026"; the old API returned "21-Jul-2026". Try both.
    # .dt.days truncates toward zero and would silently delete the nearest
    # expiry (the most liquid one), so T uses total seconds.
    expiry_dt = _parse_expiry(df["expiry"]) + EXPIRY_TIME
    df["expiry_dt"] = expiry_dt
    df["T"] = (expiry_dt - now).dt.total_seconds() / SECONDS_PER_YEAR
    df = df[df["T"] > 0]

    df["spot"] = spot
    df["r"] = RISK_FREE_RATE
    df["q"] = DIVIDEND_YIELD
    df["moneyness"] = df["strike"] / spot
    df["log_moneyness"] = np.log(df["strike"] / spot)

    if moneyness_cap is not None:
        df = df[df["log_moneyness"].abs() <= moneyness_cap]

    df = df.sort_values(["expiry_dt", "strike", "type"]).reset_index(drop=True)
    print(f"clean_chain: {n_start} contracts -> {len(df)} retained")
    return df


def load_clean_chain(symbol="NIFTY", expiry=None, force=False, **kwargs):
    """Fetch (or load cache) a single expiry, parse, clean."""
    raw, expiry = fetch_chain(symbol, expiry, force=force)
    df, spot = parse_chain(raw)
    return clean_chain(df, spot, **kwargs), spot


def fetch_surface(symbol="NIFTY", n_expiries=4, force=False,
                  pause=1.0, **clean_kwargs):
    """
    Build a multi-expiry surface by looping over expiries.

    v3 returns one expiry per call, so this is several requests. Pause
    between them to stay under NSE's rate limiting.
    """
    symbol = symbol.upper()
    expiries = fetch_expiries(symbol, force=force)[:n_expiries]
    print(f"Building surface for {symbol} over {len(expiries)} expiries: {expiries}")

    frames, spot = [], np.nan
    for i, exp in enumerate(expiries):
        try:
            raw, _ = fetch_chain(symbol, exp, force=force)
            df, spot = parse_chain(raw)
            frames.append(df)
        except Exception as e:
            print(f"  skipping {exp}: {e}")
        if i < len(expiries) - 1:
            time.sleep(pause)

    if not frames:
        raise RuntimeError(f"No expiries fetched for {symbol}")

    combined = pd.concat(frames, ignore_index=True)
    return clean_chain(combined, spot, **clean_kwargs), spot


if __name__ == "__main__":
    # Use a monthly expiry, not the nearest weekly: at 1-3 days to expiry the
    # chain is nearly all intrinsic and IV inversion is ill-conditioned.
    expiry = pick_expiry("NIFTY", min_days=21)
    df, spot = load_clean_chain("NIFTY", expiry=expiry, moneyness_cap=0.15)

    print(f"\nSpot: {spot}   Expiry: {expiry}")
    print(f"Shape: {df.shape}   T = {df['T'].iloc[0]:.4f} years")

    # OTM only -- puts below spot, calls above. ITM contracts on an index chain
    # are illiquid and their quotes produce a spiky, unusable smile.
    otm = df[((df["type"] == "put") & (df["strike"] < spot))
             | ((df["type"] == "call") & (df["strike"] > spot))]
    print(f"\nOTM contracts: {len(otm)} of {len(df)}")
    print(otm.groupby("type").agg(n=("strike", "size"),
                                  lo=("strike", "min"),
                                  hi=("strike", "max"),
                                  iv_lo=("nse_iv", "min"),
                                  iv_hi=("nse_iv", "max")).to_string())

    cols = ["strike", "type", "bidPrice", "askPrice", "midPrice",
            "volume", "openInterest", "nse_iv", "log_moneyness"]
    print(f"\nAround the money:\n{otm.iloc[len(otm)//2 - 4:len(otm)//2 + 4][cols].to_string()}")

    # Full surface -- only once single-expiry inversion works.
    # surf, spot = fetch_surface("NIFTY", n_expiries=4, moneyness_cap=0.15)