# mexc_api.py
import ccxt
import pandas as pd
import json
import os
import time
import requests
from config import API_KEY, API_SECRET

CHART_TIMEZONE = "Europe/Istanbul"

spot_exchange = ccxt.mexc({
    'apiKey': API_KEY,
    'secret': API_SECRET,
    'enableRateLimit': True,
    'timeout': 10000,
})

swap_exchange = ccxt.mexc({
    'apiKey': API_KEY,
    'secret': API_SECRET,
    'enableRateLimit': True,
    'timeout': 10000,
    'options': {'defaultType': 'swap'}
})

_SPOT_MARKETS = None
_SWAP_MARKETS = None
_MARKETS_FAILED = False
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mexc_symbols_cache.json")


def _apply_markets_to_exchange(ex, markets):
    if not markets:
        return
    ex.markets = markets
    ex.symbols = list(markets.keys())
    ex.markets_by_id = {m.get("id"): m for m in markets.values() if m.get("id")}


def _build_swap_markets_from_contract_detail():
    url = "https://contract.mexc.com/api/v1/contract/detail"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("data") or []
    markets = {}
    for it in items:
        base = it.get("baseCoin")
        quote = it.get("quoteCoin")
        settle = it.get("settleCoin") or quote
        market_id = it.get("symbol")
        if not base or not quote or not market_id:
            continue
        symbol = f"{base}/{quote}:{settle}"
        markets[symbol] = {
            "id": market_id,
            "symbol": symbol,
            "base": base,
            "quote": quote,
            "settle": settle,
            "type": "swap",
            "contract": True,
            "spot": False,
            "swap": True,
            "future": False,
            "option": False,
            "linear": True,
            "info": it,
        }
    return markets


def _save_symbols_cache(spot_markets, swap_markets):
    try:
        data = {
            "ts": int(time.time()),
            "spot": list(spot_markets.keys()) if spot_markets else [],
            "swap": list(swap_markets.keys()) if swap_markets else [],
        }
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def _load_symbols_cache():
    try:
        if not os.path.exists(CACHE_PATH):
            return None
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return None


def _load_markets():
    global _SPOT_MARKETS, _SWAP_MARKETS, _MARKETS_FAILED
    if _SPOT_MARKETS is None or _SWAP_MARKETS is None:
        if _SWAP_MARKETS is None:
            try:
                _SWAP_MARKETS = _build_swap_markets_from_contract_detail()
                _apply_markets_to_exchange(swap_exchange, _SWAP_MARKETS)
                _save_symbols_cache(_SPOT_MARKETS or {}, _SWAP_MARKETS)
                _MARKETS_FAILED = True
            except Exception:
                pass
        if not _MARKETS_FAILED and (_SPOT_MARKETS is None or _SWAP_MARKETS is None):
            try:
                _SPOT_MARKETS = spot_exchange.load_markets()
                if _SWAP_MARKETS is None:
                    _SWAP_MARKETS = swap_exchange.load_markets()
                _save_symbols_cache(_SPOT_MARKETS, _SWAP_MARKETS)
            except Exception:
                _MARKETS_FAILED = True
        cache = _load_symbols_cache()
        if cache:
            if _SPOT_MARKETS is None:
                _SPOT_MARKETS = {s: {} for s in cache.get("spot", [])}
            if _SWAP_MARKETS is None:
                _SWAP_MARKETS = {s: {} for s in cache.get("swap", [])}
        if _SPOT_MARKETS is None:
            _SPOT_MARKETS = {}
        if _SWAP_MARKETS is None:
            _SWAP_MARKETS = {}
    return _SPOT_MARKETS, _SWAP_MARKETS


def _select_exchange(symbol):
    spot, swap = _load_markets()
    if symbol in swap:
        return swap_exchange
    return spot_exchange


def _to_chart_timezone(df):
    if df.empty:
        return df
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df['timestamp'] = df['timestamp'].dt.tz_convert(CHART_TIMEZONE)
    df['timestamp'] = df['timestamp'].dt.tz_localize(None)
    return df


def fetch_ohlcv(symbol, timeframe='1h', limit=1000):
    ex = _select_exchange(symbol)
    bars = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df = _to_chart_timezone(df)
    df.set_index('timestamp', inplace=True)
    return df


_LATEST_BARS_CACHE = {}


def fetch_latest_bars(symbol, timeframe='1h', limit=2, ttl_seconds=1.5):
    """Very light OHLCV poll for live-UI ticking.

    Only asks the exchange for the last ``limit`` bars (2 by default: the
    last closed bar plus the one still forming) instead of a full history
    fetch. Used to (a) detect that a new candle has closed, so a full
    reload/recompute is actually needed, and (b) read the still-forming
    candle's live O/H/L/C so a chart can show real price movement between
    closes, all while keeping network traffic minimal. A short in-process
    cache collapses bursts of near-simultaneous calls (e.g. more than one
    live chart window open on the same symbol/timeframe) into one request.
    """
    key = (symbol, timeframe, int(limit))
    now = time.time()
    cached = _LATEST_BARS_CACHE.get(key)
    if cached and (now - cached[0]) < ttl_seconds:
        return cached[1]
    df = fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    _LATEST_BARS_CACHE[key] = (now, df)
    return df


def fetch_ohlcv_range(symbol, timeframe, since_ms, limit=1000, max_bars=None, verbose=False):
    ex = _select_exchange(symbol)
    all_bars = []
    next_since = since_ms
    prev_last_ts = None
    batch_num = 0
    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=next_since, limit=limit)
        if not batch:
            break

        all_bars.extend(batch)
        batch_num += 1
        if verbose:
            print(f"Fetched batch {batch_num}: {len(batch)} bars, total {len(all_bars)}")
        if max_bars is not None and len(all_bars) >= max_bars:
            all_bars = all_bars[:max_bars]
            break

        last_ts = batch[-1][0]
        if prev_last_ts is not None and last_ts <= prev_last_ts:
            break
        prev_last_ts = last_ts
        next_since = last_ts + 1

    df = pd.DataFrame(all_bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df = _to_chart_timezone(df)
    df.set_index('timestamp', inplace=True)
    return df


def get_markets():
    spot, swap = _load_markets()
    merged = dict(spot)
    for k, v in swap.items():
        if k not in merged:
            merged[k] = v
    return merged


def get_swap_symbols():
    _, swap = _load_markets()
    return [s for s in swap.keys() if "/USDT:" in s and s.endswith(":USDT")]


def get_swap_symbols_ranked(sort_by="volume", descending=True):
    """Return all live MEXC USDT-M perpetuals in a MEXC-like sortable order.

    Uses the exchange ticker feed, so newly listed crypto, stock/RWA and commodity
    contracts appear automatically without a hard-coded symbol list.
    """
    symbols = get_swap_symbols()
    try:
        tickers = swap_exchange.fetch_tickers(symbols)
    except Exception:
        tickers = {}
    def num(t, *keys):
        for k in keys:
            v=(t or {}).get(k)
            if v is not None:
                try: return float(v)
                except Exception: pass
        return 0.0
    def key(sym):
        t=tickers.get(sym) or {}
        if sort_by=="change":
            return num(t,"percentage","change")
        if sort_by=="price":
            return num(t,"last","close")
        if sort_by=="symbol":
            return sym
        # quoteVolume is closest to the Futures market volume ordering.
        return num(t,"quoteVolume","baseVolume")
    return sorted(symbols,key=key,reverse=(descending and sort_by!="symbol"))


def classify_swap_symbol(symbol):
    """UI category only; the contract remains the exact MEXC symbol."""
    s=str(symbol).upper()
    # MEXC naming is not stable across commodity/RWA listings. Match both
    # display-style aliases and compact contract bases (GOLD, XAU, USOIL...).
    commodity_tokens = (
        "GOLD", "XAU", "XAUT", "SILVER", "XAG", "USOIL", "UKOIL",
        "WTI", "BRENT", "OIL", "XCU", "COPPER", "XPT", "PLATINUM"
    )
    base = s.split("/")[0].replace("-", "").replace("_", "")
    if any(tok in base for tok in commodity_tokens):
        return "Commodities"
    # MEXC stock contracts commonly expose STOCK in market id/info or recognizable
    # equity wrappers. Keep an inclusive TradFi bucket rather than dropping them.
    _, swaps=_load_markets()
    info=(swaps.get(symbol) or {}).get("info") or {}
    raw=(" ".join(str(v) for v in info.values())).upper()
    if "STOCK" in raw or "EQUITY" in raw:
        return "Stocks"
    return "Crypto"


def resolve_symbol(symbol):
    markets = get_markets()
    if symbol in markets:
        return symbol

    sym = symbol.upper()
    if sym in markets:
        return sym

    # Project default: unquoted symbols resolve to USDT pairs first.
    compact = sym.replace("/", "").replace("_", "").replace("-", "")
    for candidate in (f"{compact}/USDT:USDT", f"{compact}/USDT"):
        if candidate in markets:
            return candidate
    if compact.endswith("USDT") and len(compact) > 4:
        base = compact[:-4]
        for candidate in (f"{base}/USDT:USDT", f"{base}/USDT"):
            if candidate in markets:
                return candidate

    # Map futures format like USOILUSDT.P -> USOIL/USDT:USDT
    if sym.endswith(".P"):
        core = sym[:-2]
        core_clean = core.replace("/", "").replace("_", "").replace("-", "")
        for quote in ("USDT", "USDC", "USD"):
            if core_clean.endswith(quote):
                base = core_clean[:-len(quote)]
                candidate = f"{base}/{quote}:{quote}"
                if candidate in markets:
                    return candidate

    # Try common separators
    alt = sym.replace("_", "/").replace("-", "/")
    if alt in markets:
        return alt

    # Case-insensitive fallback
    for key in markets.keys():
        if key.upper() == sym:
            return key

    return None
