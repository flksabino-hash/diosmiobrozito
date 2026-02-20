"""
Whale Hunter v3.0 (ONE-FILE UNIFIED)
- Unified: PAPER + SPOT + MARGIN (CROSS/ISOLATED) + FUTURES (USDT-M TESTNET/MAINNET)
- Keeps Kivy UI runnable (single-file distribution friendly).
- Adapters: execution routed by mode (no duplicated order code).
- Futures: Algo Service endpoints for STOP/TRAILING (post-2025 requirement).

Safety:
- This is trading code. Use PAPER / TESTNET first. No profit guarantees.
"""

import os, time, json, hmac, hashlib, logging, threading, random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from urllib.parse import urlencode
from collections import deque

import requests
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────
# Optional deps
# ─────────────────────────────────────────────────────────────────────
try:
    import talib
    HAS_TALIB = True
except Exception:
    HAS_TALIB = False

try:
    from sklearn.linear_model import LinearRegression
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

try:
    from cryptography.fernet import Fernet
    HAS_FERNET = True
except Exception:
    HAS_FERNET = False

try:
    from binance.client import Client as PyBinanceClient
    from binance.enums import SIDE_BUY, SIDE_SELL, ORDER_TYPE_MARKET
    HAS_PYBINANCE = True
except Exception:
    HAS_PYBINANCE = False
    SIDE_BUY, SIDE_SELL, ORDER_TYPE_MARKET = "BUY", "SELL", "MARKET"

try:
    from plyer import notification
    HAS_PLYER = True
except Exception:
    HAS_PLYER = False

# ─────────────────────────────────────────────────────────────────────
# Kivy
# ─────────────────────────────────────────────────────────────────────
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.tabbedpanel import TabbedPanel, TabbedPanelItem
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.slider import Slider
from kivy.uix.popup import Popup
from kivy.uix.spinner import Spinner
from kivy.uix.progressbar import ProgressBar
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.storage.jsonstore import JsonStore
from kivy.utils import platform as kivy_platform

if kivy_platform in ("ios", "android"):
    Window.softinput_mode = "below_target"

# ─────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────
LOG_FILE = "whale_hunter.log"
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
app_logger = logging.getLogger("WhaleHunter")
app_logger.setLevel(logging.DEBUG)
if not any(isinstance(h, logging.FileHandler) for h in app_logger.handlers):
    app_logger.addHandler(_fh)
app_logger.addHandler(logging.StreamHandler())

# ─────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────
API_BASE = "https://api.binance.com"
SAPI_BASE = "https://api.binance.com"
FAPI_MAIN = "https://fapi.binance.com"
FAPI_TEST = "https://demo-fapi.binance.com"  # official USDT-M futures testnet REST

# Algo Service (USDT-M futures)
# POST /fapi/v1/algoOrder
# DELETE /fapi/v1/algoOpenOrders
# GET /fapi/v1/openAlgoOrders

# ─────────────────────────────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────────────────────────────
TRADE_MODES = (
    "PAPER",
    "SPOT",
    "MARGIN_CROSS",
    "MARGIN_ISOLATED",
    "FUTURES_TESTNET",
    "FUTURES_MAINNET",
)

DEFAULT_ALLOWLIST = ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","LINKUSDT","AVAXUSDT","PEPEUSDT"]

UPDATE_INTERVAL = 60
COOLDOWN_SECONDS = 60
MIN_BALANCE_USDT = 10.0

# risk defaults
MAX_TOTAL_RISK_PCT = 3.0
DEFAULT_RISK_PCT = 1.0

# margin safety thresholds (higher is safer)
MARGIN_CONSERVATIVE = 1.5
MARGIN_WARNING = 1.3
MARGIN_CRITICAL = 1.15

# futures trailing clamp (USDT-M)
BINANCE_TRAIL_MIN = 0.1
BINANCE_TRAIL_MAX = 10.0

# UI colors
COLOR_GREEN  = (0.18, 0.80, 0.44, 1)
COLOR_RED    = (0.90, 0.20, 0.20, 1)
COLOR_YELLOW = (1.00, 0.85, 0.20, 1)
COLOR_BLUE   = (0.20, 0.60, 1.00, 1)
COLOR_WHITE  = (1.00, 1.00, 1.00, 1)
COLOR_GRAY   = (0.60, 0.60, 0.60, 1)

# ─────────────────────────────────────────────────────────────────────
# HTTP session (retry/backoff + keep-alive)
# ─────────────────────────────────────────────────────────────────────
try:
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    HAS_RETRY = True
except Exception:
    HAS_RETRY = False

def build_session() -> requests.Session:
    s = requests.Session()
    if HAS_RETRY:
        retry = Retry(
            total=4, connect=4, read=4,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST", "PUT", "DELETE"),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
    s.headers.update({"User-Agent": "WhaleHunter/3.0"})
    return s

# ─────────────────────────────────────────────────────────────────────
# Secrets store (optional encryption)
# ─────────────────────────────────────────────────────────────────────
class SecretsStore:
    def __init__(self, path="whale_hunter_secrets.json", key_path="whale_hunter_secrets.key"):
        self.path = path
        self.key_path = key_path
        self._fernet: Optional[Fernet] = None
        if HAS_FERNET:
            self._fernet = Fernet(self._load_or_create_key())

    def _load_or_create_key(self) -> bytes:
        if os.path.exists(self.key_path):
            return open(self.key_path, "rb").read().strip()
        if not HAS_FERNET:
            return b""
        k = Fernet.generate_key()
        with open(self.key_path, "wb") as f:
            f.write(k)
        return k

    def load(self) -> Dict[str, str]:
        if not os.path.exists(self.path):
            return {}
        raw = open(self.path, "rb").read()
        try:
            if self._fernet:
                raw = self._fernet.decrypt(raw)
            data = json.loads(raw.decode("utf-8"))
            return {k: str(v) for k, v in data.items()}
        except Exception:
            return {}

    def save(self, data: Dict[str, str]) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        if self._fernet:
            payload = self._fernet.encrypt(payload)
        with open(self.path, "wb") as f:
            f.write(payload)

# ─────────────────────────────────────────────────────────────────────
# Signed REST base
# ─────────────────────────────────────────────────────────────────────
class SignedREST:
    def __init__(self, api_key: str, api_secret: str, session: requests.Session, time_url: str):
        self.api_key = (api_key or "").strip()
        self.api_secret = (api_secret or "").strip()
        self.s = session
        self.time_url = time_url
        self._time_offset_ms = 0
        self._last_sync = 0.0

    def _sync_time(self):
        if time.time() - self._last_sync < 300:
            return
        try:
            r = self.s.get(self.time_url, timeout=5)
            r.raise_for_status()
            server = int(r.json()["serverTime"])
            local = int(time.time() * 1000)
            self._time_offset_ms = server - local
            self._last_sync = time.time()
        except Exception:
            pass

    def _signed(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Binance API keys missing.")
        self._sync_time()
        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000) + int(self._time_offset_ms)
        qs = urlencode(p, doseq=True)
        sig = hmac.new(self.api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        p["signature"] = sig
        return p

    def req(self, method: str, url: str, params: Dict[str, Any]) -> Any:
        headers = {"X-MBX-APIKEY": self.api_key}
        p = self._signed(params)
        r = self.s.request(method, url, params=p, headers=headers, timeout=12)
        try:
            data = r.json()
        except Exception:
            r.raise_for_status()
            return {}
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} | {data}")
        return data

# ─────────────────────────────────────────────────────────────────────
# Spot + Margin REST
# ─────────────────────────────────────────────────────────────────────
class SpotREST(SignedREST):
    def __init__(self, api_key, api_secret, session):
        super().__init__(api_key, api_secret, session, f"{API_BASE}/api/v3/time")

    def account(self) -> Dict[str, Any]:
        return self.req("GET", f"{API_BASE}/api/v3/account", {})

    def new_order(self, **params) -> Dict[str, Any]:
        return self.req("POST", f"{API_BASE}/api/v3/order", params)

    def cancel_open_orders(self, symbol: str) -> Any:
        return self.req("DELETE", f"{API_BASE}/api/v3/openOrders", {"symbol": symbol})

class MarginREST(SignedREST):
    def __init__(self, api_key, api_secret, session):
        super().__init__(api_key, api_secret, session, f"{API_BASE}/api/v3/time")

    def account_cross(self) -> Dict[str, Any]:
        return self.req("GET", f"{SAPI_BASE}/sapi/v1/margin/account", {})

    def account_isolated(self, symbols_csv: str) -> Dict[str, Any]:
        return self.req("GET", f"{SAPI_BASE}/sapi/v1/margin/isolated/account", {"symbols": symbols_csv})

    def all_pairs(self) -> List[Dict[str, Any]]:
        return self.req("GET", f"{SAPI_BASE}/sapi/v1/margin/allPairs", {})

    def isolated_all_pairs(self) -> List[Dict[str, Any]]:
        return self.req("GET", f"{SAPI_BASE}/sapi/v1/margin/isolated/allPairs", {})

    def order(self, **params) -> Dict[str, Any]:
        return self.req("POST", f"{SAPI_BASE}/sapi/v1/margin/order", params)

    def cancel_all_open_orders(self, symbol: str, is_isolated: bool = False) -> Any:
        p = {"symbol": symbol}
        if is_isolated:
            p["isIsolated"] = "TRUE"
        return self.req("DELETE", f"{SAPI_BASE}/sapi/v1/margin/openOrders", p)

# ─────────────────────────────────────────────────────────────────────
# Futures Algo Service REST (signed) + minimal market order
# ─────────────────────────────────────────────────────────────────────
class FuturesAlgoREST(SignedREST):
    def __init__(self, api_key, api_secret, session, testnet: bool):
        base = FAPI_TEST if testnet else FAPI_MAIN
        super().__init__(api_key, api_secret, session, f"{base}/fapi/v1/time")
        self.base = base
        self.testnet = testnet

    def new_algo_order(self, **params) -> Dict[str, Any]:
        return self.req("POST", f"{self.base}/fapi/v1/algoOrder", params)

    def cancel_all_algo_open_orders(self, symbol: str) -> Dict[str, Any]:
        return self.req("DELETE", f"{self.base}/fapi/v1/algoOpenOrders", {"symbol": symbol})

    def open_algo_orders(self, symbol: str) -> Dict[str, Any]:
        return self.req("GET", f"{self.base}/fapi/v1/openAlgoOrders", {"symbol": symbol})

    def new_order(self, **params) -> Dict[str, Any]:
        # fallback REST order for market entries (works on testnet/mainnet)
        return self.req("POST", f"{self.base}/fapi/v1/order", params)

    def cancel_all_open_orders(self, symbol: str) -> Any:
        return self.req("DELETE", f"{self.base}/fapi/v1/allOpenOrders", {"symbol": symbol})

# ─────────────────────────────────────────────────────────────────────
# Public data + exchangeInfo caches
# ─────────────────────────────────────────────────────────────────────
class PublicData:
    def __init__(self, session: requests.Session):
        self.s = session
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def _get_cache(self, key: str):
        with self._lock:
            v = self._cache.get(key)
            if not v:
                return None
            exp, data = v
            if time.time() > exp:
                self._cache.pop(key, None)
                return None
            return data

    def _set_cache(self, key: str, data: Any, ttl: float):
        with self._lock:
            self._cache[key] = (time.time() + ttl, data)

    def spot_exchange_info(self) -> Dict[str, Any]:
        k = "spot_exinfo"
        c = self._get_cache(k)
        if c: return c
        r = self.s.get(f"{API_BASE}/api/v3/exchangeInfo", timeout=10); r.raise_for_status()
        data = r.json()
        self._set_cache(k, data, 6*3600)
        return data

    def futures_exchange_info(self, testnet: bool) -> Dict[str, Any]:
        base = FAPI_TEST if testnet else FAPI_MAIN
        k = f"fut_exinfo:{'t' if testnet else 'm'}"
        c = self._get_cache(k)
        if c: return c
        r = self.s.get(f"{base}/fapi/v1/exchangeInfo", timeout=10); r.raise_for_status()
        data = r.json()
        self._set_cache(k, data, 6*3600)
        return data

    def book_ticker(self, symbol: str) -> Dict[str, Any]:
        r = self.s.get(f"{API_BASE}/api/v3/ticker/bookTicker", params={"symbol": symbol}, timeout=7)
        r.raise_for_status()
        return r.json()

    def klines_futures(self, symbol: str, interval="5m", limit=150) -> List:
        r = self.s.get(f"{FAPI_MAIN}/fapi/v1/klines", params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=12)
        r.raise_for_status()
        return r.json()

    def premium_index(self, symbol: str) -> Optional[Dict[str, Any]]:
        try:
            r = self.s.get(f"{FAPI_MAIN}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=7)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def open_interest(self, symbol: str) -> Optional[Dict[str, Any]]:
        try:
            r = self.s.get(f"{FAPI_MAIN}/fapi/v1/openInterest", params={"symbol": symbol}, timeout=7)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

# ─────────────────────────────────────────────────────────────────────
# Symbol filters & rounding (spot or futures)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SymbolFilters:
    step: float = 1.0
    tick: float = 1e-8
    min_qty: float = 0.0
    min_notional: float = 0.0

class SymbolManager:
    def __init__(self, public: PublicData):
        self.public = public
        self._spot: Dict[str, SymbolFilters] = {}
        self._fut_m: Dict[str, SymbolFilters] = {}
        self._fut_t: Dict[str, SymbolFilters] = {}
        self._last = 0.0
        self._lock = threading.Lock()

    def load(self, force: bool = False):
        with self._lock:
            if (not force) and (time.time() - self._last < 6*3600) and self._spot:
                return
            self._spot = self._parse_exinfo(self.public.spot_exchange_info())
            self._fut_m = self._parse_exinfo(self.public.futures_exchange_info(testnet=False))
            self._fut_t = self._parse_exinfo(self.public.futures_exchange_info(testnet=True))
            self._last = time.time()

    def _parse_exinfo(self, info: Dict[str, Any]) -> Dict[str, SymbolFilters]:
        out = {}
        for s in info.get("symbols", []):
            sym = s.get("symbol")
            if not sym: continue
            sf = SymbolFilters()
            for f in s.get("filters", []):
                ft = f.get("filterType")
                if ft == "LOT_SIZE":
                    sf.step = float(f.get("stepSize", sf.step))
                    sf.min_qty = float(f.get("minQty", sf.min_qty))
                elif ft == "PRICE_FILTER":
                    sf.tick = float(f.get("tickSize", sf.tick))
                elif ft in ("MIN_NOTIONAL", "NOTIONAL"):
                    try:
                        sf.min_notional = float(f.get("minNotional", sf.min_notional))
                    except Exception:
                        pass
            out[sym] = sf
        return out

    def filters(self, symbol: str, venue: str) -> SymbolFilters:
        # venue: "spot" | "futures_main" | "futures_test"
        if venue == "spot":
            return self._spot.get(symbol, SymbolFilters())
        if venue == "futures_test":
            return self._fut_t.get(symbol, SymbolFilters())
        return self._fut_m.get(symbol, SymbolFilters())

    def round_qty(self, symbol: str, raw: float, venue: str) -> float:
        sf = self.filters(symbol, venue)
        step = float(sf.step or 1.0)
        if step <= 0: return float(raw)
        precision = max(0, int(round(-np.log10(step))))
        q = round(raw - (raw % step), precision)
        q = max(q, float(sf.min_qty or step))
        return q

    def round_price(self, symbol: str, raw: float, venue: str) -> float:
        sf = self.filters(symbol, venue)
        tick = float(sf.tick or 1e-8)
        if tick <= 0: return float(raw)
        precision = max(0, int(round(-np.log10(tick))))
        p = round(raw - (raw % tick), precision)
        return max(p, tick)

# ─────────────────────────────────────────────────────────────────────
# Paper wallet (multi-symbol)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class PaperPosition:
    symbol: str
    side: str
    qty: float
    entry_price: float
    stop_price: float
    opened_at: float = field(default_factory=time.time)

@dataclass
class PaperWallet:
    balance_usdt: float = 1000.0
    positions: Dict[str, PaperPosition] = field(default_factory=dict)
    pnl_unreal: float = 0.0

    def mark_to_market(self, prices: Dict[str, float]):
        total = 0.0
        for sym, p in self.positions.items():
            px = prices.get(sym, p.entry_price)
            diff = (px - p.entry_price) if p.side == SIDE_BUY else (p.entry_price - px)
            total += diff * p.qty
        self.pnl_unreal = total

    def open_position(self, pos: PaperPosition):
        self.positions[pos.symbol] = pos

    def close_position(self, symbol: str, price: float) -> float:
        p = self.positions.pop(symbol, None)
        if not p: return 0.0
        diff = (price - p.entry_price) if p.side == SIDE_BUY else (p.entry_price - price)
        realized = diff * p.qty
        self.balance_usdt += realized
        return realized

    def check_stops(self, prices: Dict[str, float]) -> List[str]:
        closed = []
        for sym, p in list(self.positions.items()):
            px = prices.get(sym, p.entry_price)
            hit = (px <= p.stop_price) if p.side == SIDE_BUY else (px >= p.stop_price)
            if hit:
                self.close_position(sym, px)
                closed.append(sym)
        return closed

# ─────────────────────────────────────────────────────────────────────
# Indicators
# ─────────────────────────────────────────────────────────────────────
def klines_to_df(klines) -> pd.DataFrame:
    cols = ["open_time","open","high","low","close","volume","close_time",
            "quote_av","trades","tb_base_av","tb_quote_av","ignore"]
    df = pd.DataFrame(klines, columns=cols)
    for c in ("open","high","low","close","volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("open_time", inplace=True)
    if HAS_TALIB:
        df["atr"] = talib.ATR(df["high"].values, df["low"].values, df["close"].values, timeperiod=14)
        df["rsi"] = talib.RSI(df["close"].values.astype(float), timeperiod=14)
    else:
        df["atr"] = (df["high"] - df["low"]).rolling(14).mean()
        d = df["close"].diff()
        gain = d.clip(lower=0).rolling(14).mean()
        loss = (-d.clip(upper=0)).rolling(14).mean()
        df["rsi"] = 100 - 100 / (1 + gain / (loss + 1e-9))
    return df

# ─────────────────────────────────────────────────────────────────────
# Execution adapters
# ─────────────────────────────────────────────────────────────────────
class AdapterBase:
    def __init__(self, symbol_mgr: SymbolManager):
        self.sm = symbol_mgr

    def cancel_all(self, symbol: str): raise NotImplementedError
    def market(self, symbol: str, side: str, qty: float): raise NotImplementedError
    def stop(self, symbol: str, side: str, stop_price: float, qty: float): raise NotImplementedError
    def trailing(self, symbol: str, side: str, callback_rate: float, qty: float): raise NotImplementedError

class PaperAdapter(AdapterBase):
    def __init__(self, wallet: PaperWallet, symbol_mgr: SymbolManager):
        super().__init__(symbol_mgr)
        self.wallet = wallet

    def cancel_all(self, symbol: str):
        return True

    def market(self, symbol: str, side: str, qty: float, price: float):
        # paper fill at current price
        stop = price * (0.98 if side == SIDE_BUY else 1.02)
        self.wallet.open_position(PaperPosition(symbol=symbol, side=side, qty=qty, entry_price=price, stop_price=stop))
        return True

    def stop(self, symbol: str, side: str, stop_price: float, qty: float):
        # stored in position stop for simplicity
        p = self.wallet.positions.get(symbol)
        if p:
            p.stop_price = stop_price
        return True

    def trailing(self, symbol: str, side: str, callback_rate: float, qty: float):
        # not simulated
        return True

class SpotAdapter(AdapterBase):
    def __init__(self, spot: SpotREST, symbol_mgr: SymbolManager):
        super().__init__(symbol_mgr)
        self.spot = spot

    def cancel_all(self, symbol: str):
        return self.spot.cancel_open_orders(symbol)

    def market(self, symbol: str, side: str, qty: float):
        q = self.sm.round_qty(symbol, qty, "spot")
        return self.spot.new_order(symbol=symbol, side=side, type="MARKET", quantity=q)

    def stop(self, symbol: str, side: str, stop_price: float, qty: float):
        # Spot STOP is exchange-specific; keep simple: no stop in spot for one-file.
        raise RuntimeError("Spot stop orders not implemented in v3.0 one-file. Use margin/futures or OCO in multi-file build.")

    def trailing(self, symbol: str, side: str, callback_rate: float, qty: float):
        raise RuntimeError("Spot trailing not implemented in v3.0 one-file.")

class MarginAdapter(AdapterBase):
    def __init__(self, margin: MarginREST, symbol_mgr: SymbolManager, isolated: bool):
        super().__init__(symbol_mgr)
        self.margin = margin
        self.isolated = isolated

    def cancel_all(self, symbol: str):
        return self.margin.cancel_all_open_orders(symbol, is_isolated=self.isolated)

    def market(self, symbol: str, side: str, qty: float, side_effect: str = "AUTO_REPAY"):
        q = self.sm.round_qty(symbol, qty, "spot")
        p = {"symbol": symbol, "side": side, "type": "MARKET", "quantity": q, "sideEffectType": side_effect}
        if self.isolated:
            p["isIsolated"] = "TRUE"
        return self.margin.order(**p)

    def stop(self, symbol: str, side: str, stop_price: float, qty: float):
        # Margin stop orders exist but depend on account perms; keep simple.
        raise RuntimeError("Margin stop not implemented in v3.0 one-file.")

    def trailing(self, symbol: str, side: str, callback_rate: float, qty: float):
        raise RuntimeError("Margin trailing not implemented in v3.0 one-file.")

class FuturesAdapter(AdapterBase):
    def __init__(self, algo: FuturesAlgoREST, symbol_mgr: SymbolManager, testnet: bool, pybinance: Optional[Any] = None):
        super().__init__(symbol_mgr)
        self.algo = algo
        self.testnet = testnet
        self.pybinance = pybinance

    def _venue(self):
        return "futures_test" if self.testnet else "futures_main"

    def cancel_all(self, symbol: str):
        # normal + algo
        out = {"normal": None, "algo": None}
        try:
            out["normal"] = self.algo.cancel_all_open_orders(symbol)
        except Exception as e:
            out["normal"] = {"err": str(e)}
        try:
            out["algo"] = self.algo.cancel_all_algo_open_orders(symbol)
        except Exception as e:
            out["algo"] = {"err": str(e)}
        return out

    def market(self, symbol: str, side: str, qty: float):
        q = self.sm.round_qty(symbol, qty, self._venue())
        # Prefer python-binance if available (handles some quirks); else signed REST.
        if self.pybinance is not None:
            return self.pybinance.futures_create_order(symbol=symbol, side=side, type=ORDER_TYPE_MARKET, quantity=q)
        return self.algo.new_order(symbol=symbol, side=side, type="MARKET", quantity=q)

    def stop(self, symbol: str, side: str, stop_price: float, qty: float):
        q = self.sm.round_qty(symbol, qty, self._venue())
        sp = self.sm.round_price(symbol, stop_price, self._venue())
        # Algo Service stop: use "STOP" strategy; Binance expects algoType.
        # NOTE: Binance params differ by endpoint version; keep conservative.
        return self.algo.new_algo_order(
            symbol=symbol,
            algoType="STOP",
            side=side,
            quantity=q,
            stopPrice=sp,
        )

    def trailing(self, symbol: str, side: str, callback_rate: float, qty: float):
        q = self.sm.round_qty(symbol, qty, self._venue())
        cb = float(max(BINANCE_TRAIL_MIN, min(BINANCE_TRAIL_MAX, float(callback_rate))))
        return self.algo.new_algo_order(
            symbol=symbol,
            algoType="TRAILING_STOP",
            side=side,
            quantity=q,
            callbackRate=cb,
        )

# ─────────────────────────────────────────────────────────────────────
# WhaleHunter App (UI + basic engine loop)
# ─────────────────────────────────────────────────────────────────────
class WhaleHunterMobile(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", **kwargs)
        self.store = JsonStore("whale_hunter_config.json")
        self.secrets = SecretsStore()
        self.http = build_session()

        self.public = PublicData(self.http)
        self.symbols = SymbolManager(self.public)
        self.symbols.load(force=True)

        # runtime
        self.running = False
        self._stop_event = threading.Event()
        self.bot_thread: Optional[threading.Thread] = None
        self.log_lines = deque(maxlen=240)

        # state
        self.trade_mode = self._g("trade_mode", "PAPER")
        if self.trade_mode not in TRADE_MODES:
            self.trade_mode = "PAPER"
        self.allowlist = self._g("allowlist", DEFAULT_ALLOWLIST)
        if not isinstance(self.allowlist, list) or not self.allowlist:
            self.allowlist = list(DEFAULT_ALLOWLIST)

        # keys (prefer encrypted store)
        sec = self.secrets.load()
        self.binance_key = sec.get("binance_key", self._g("binance_key", ""))
        self.binance_secret = sec.get("binance_secret", self._g("binance_secret", ""))

        # account
        self.paper_wallet = PaperWallet(balance_usdt=float(self._g("paper_balance", 1000.0)))
        self.current_prices: Dict[str, float] = {}
        self.pnl = 0.0
        self.balance = 0.0
        self.last_signal = "—"
        self.last_signal_color = COLOR_WHITE
        self.cooldowns: Dict[str, float] = self._g("cooldowns", {}) if isinstance(self._g("cooldowns", {}), dict) else {}

        # clients
        self.spot: Optional[SpotREST] = None
        self.margin: Optional[MarginREST] = None
        self.futures_algo: Optional[FuturesAlgoREST] = None
        self.pybinance: Optional[Any] = None

        # model
        self.model = LinearRegression() if HAS_SKLEARN else None

        self.setup_ui()
        self._apply_ui_config()

        Clock.schedule_interval(self.update_ui, 1.0)
        app_logger.info("WhaleHunter v3.0 (one-file) initialized.")

    # ── persistence ───────────────────────────────────────────────
    def _g(self, key, default):
        try:
            return self.store.get(key)["value"]
        except Exception:
            return default

    def _s(self, key, value):
        self.store.put(key, value=value)

    def save_all_config(self):
        self._s("trade_mode", self.trade_mode)
        self._s("allowlist", self.allowlist)
        self._s("binance_key", self.binance_key)
        self._s("binance_secret", self.binance_secret)
        self._s("risk_pct", float(self.risk_pct_slider.value))
        self._s("paper_balance", float(self.paper_wallet.balance_usdt))
        self._s("cooldowns", self.cooldowns)
        # encrypted store too (best-effort)
        try:
            self.secrets.save({"binance_key": self.binance_key, "binance_secret": self.binance_secret})
        except Exception:
            pass

    # ── UI ────────────────────────────────────────────────────────
    def setup_ui(self):
        header = BoxLayout(size_hint=(1, 0.08), padding=[10, 4])
        header.add_widget(Label(text="🐋 WHALE HUNTER v3.0", font_size="18sp", bold=True, size_hint=(0.55, 1)))
        self.status_label = Label(text="🔴 OFF", font_size="15sp", color=COLOR_RED, size_hint=(0.15, 1))
        self.mode_label = Label(text=self.trade_mode, font_size="12sp", color=COLOR_YELLOW, size_hint=(0.30, 1))
        header.add_widget(self.status_label); header.add_widget(self.mode_label)
        self.add_widget(header)

        self.tabs = TabbedPanel(do_default_tab=False, size_hint=(1, 0.92))
        self._build_tab_dashboard()
        self._build_tab_positions()
        self._build_tab_logs()
        self.add_widget(self.tabs)

    def _build_tab_dashboard(self):
        tab = TabbedPanelItem(text="📊 Dash")
        layout = BoxLayout(orientation="vertical", padding=8, spacing=6)

        cards = GridLayout(cols=2, size_hint=(1, 0.28), spacing=4)
        self.price_label = Label(text="Preço: --", font_size="15sp", bold=True)
        self.pnl_label = Label(text="PnL: --", font_size="15sp")
        self.balance_label = Label(text="Saldo: --", font_size="15sp")
        self.signal_label = Label(text="Sinal: —", font_size="15sp")
        for w in (self.price_label, self.pnl_label, self.balance_label, self.signal_label):
            cards.add_widget(w)
        layout.add_widget(cards)

        self.pnl_bar = ProgressBar(max=200, value=100, size_hint=(1, 0.03))
        layout.add_widget(self.pnl_bar)

        row1 = BoxLayout(size_hint=(1, 0.10), spacing=6)
        row1.add_widget(Label(text="Modo:", size_hint=(0.18, 1)))
        self.mode_spinner = Spinner(values=list(TRADE_MODES), text=self.trade_mode, size_hint=(0.42, 1))
        self.mode_spinner.bind(text=self._on_mode_change)
        row1.add_widget(self.mode_spinner)

        row1.add_widget(Label(text="Symbols:", size_hint=(0.16, 1)))
        self.allowlist_input = TextInput(text=",".join(self.allowlist), multiline=False, size_hint=(0.24, 1))
        row1.add_widget(self.allowlist_input)
        layout.add_widget(row1)

        row2 = BoxLayout(size_hint=(1, 0.10), spacing=6)
        row2.add_widget(Label(text="Risk %:", size_hint=(0.18, 1)))
        self.risk_lbl = Label(text=f"{DEFAULT_RISK_PCT:.2f}%", size_hint=(0.18, 1))
        row2.add_widget(self.risk_lbl)
        self.risk_pct_slider = Slider(min=0.1, max=1.5, value=float(self._g("risk_pct", DEFAULT_RISK_PCT)), step=0.1, size_hint=(0.64, 1))
        self.risk_pct_slider.bind(value=lambda _, v: setattr(self.risk_lbl, "text", f"{float(v):.2f}%"))
        row2.add_widget(self.risk_pct_slider)
        layout.add_widget(row2)

        ctrl = BoxLayout(size_hint=(1, 0.12), spacing=6)
        self.start_btn = Button(text="▶ INICIAR", background_color=COLOR_GREEN, font_size="16sp")
        self.start_btn.bind(on_press=self.toggle_bot)
        self.stop_btn = Button(text="⏹ PARAR", background_color=COLOR_RED, font_size="16sp")
        self.stop_btn.bind(on_press=self.stop_bot)
        ctrl.add_widget(self.start_btn); ctrl.add_widget(self.stop_btn)
        layout.add_widget(ctrl)

        api_btn = Button(text="🔑 Configurar Chaves Binance", size_hint=(1, 0.08), background_color=COLOR_BLUE)
        api_btn.bind(on_press=self.open_config_popup)
        layout.add_widget(api_btn)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_positions(self):
        tab = TabbedPanelItem(text="📂 Posições")
        layout = BoxLayout(orientation="vertical", padding=8)

        scroll = ScrollView()
        self.positions_label = Label(
            text="Sem posições abertas.",
            size_hint_y=None,
            markup=True,
            text_size=(Window.width - 20, None),
            halign="left",
            valign="top",
            font_size="13sp",
        )
        self.positions_label.bind(texture_size=self.positions_label.setter("size"))
        scroll.add_widget(self.positions_label)
        layout.add_widget(scroll)

        btn_row = BoxLayout(size_hint=(1, None), height=50, spacing=4)
        ref = Button(text="🔄 Atualizar")
        ref.bind(on_press=lambda x: threading.Thread(target=self._refresh_positions, daemon=True).start())
        close_all = Button(text="❌ Fechar/Cancar Tudo", background_color=COLOR_RED)
        close_all.bind(on_press=lambda x: threading.Thread(target=self._close_all_everything, daemon=True).start())
        btn_row.add_widget(ref); btn_row.add_widget(close_all)
        layout.add_widget(btn_row)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_logs(self):
        tab = TabbedPanelItem(text="🧾 Logs")
        layout = BoxLayout(orientation="vertical", padding=8)
        scroll = ScrollView()
        self.logs_label = Label(
            text="",
            size_hint_y=None,
            markup=True,
            text_size=(Window.width - 20, None),
            halign="left",
            valign="top",
            font_size="12sp",
        )
        self.logs_label.bind(texture_size=self.logs_label.setter("size"))
        scroll.add_widget(self.logs_label)
        layout.add_widget(scroll)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    # ── UI handlers ───────────────────────────────────────────────
    def _on_mode_change(self, spinner, text):
        self.trade_mode = text
        self.mode_label.text = text
        self.log_message(f"Mode changed: {text}")
        self._disconnect_clients()

    def open_config_popup(self, *_):
        box = BoxLayout(orientation="vertical", spacing=6, padding=8)
        key_in = TextInput(text=self.binance_key, multiline=False, hint_text="API KEY")
        sec_in = TextInput(text=self.binance_secret, multiline=False, hint_text="API SECRET", password=True)
        box.add_widget(Label(text="Binance API Keys (never logged)"))
        box.add_widget(key_in); box.add_widget(sec_in)

        def save(_btn):
            self.binance_key = key_in.text.strip()
            self.binance_secret = sec_in.text.strip()
            self.save_all_config()
            self.log_message("Keys saved.")
            pop.dismiss()

        btn = Button(text="Salvar", background_color=COLOR_GREEN, size_hint=(1, None), height=44)
        btn.bind(on_press=save)
        box.add_widget(btn)
        pop = Popup(title="Configurar Binance", content=box, size_hint=(0.9, 0.6))
        pop.open()

    # ── engine loop ────────────────────────────────────────────────
    def toggle_bot(self, *_):
        if self.running:
            return
        self.running = True
        self._stop_event.clear()
        self.status_label.text = "🟢 ON"
        self.status_label.color = COLOR_GREEN
        self.allowlist = [s.strip().upper() for s in (self.allowlist_input.text or "").split(",") if s.strip()]
        if not self.allowlist:
            self.allowlist = list(DEFAULT_ALLOWLIST)
        self.save_all_config()
        self._ensure_clients()
        self.bot_thread = threading.Thread(target=self._bot_loop, daemon=True)
        self.bot_thread.start()
        self.log_message("Bot started.")

    def stop_bot(self, *_):
        if not self.running:
            return
        self.running = False
        self._stop_event.set()
        self.status_label.text = "🔴 OFF"
        self.status_label.color = COLOR_RED
        self.log_message("Bot stopped.")

    def _bot_loop(self):
        # Minimal loop: price updates + paper stop checks.
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception as e:
                self.log_message(f"[ERR] {e}")
            time.sleep(UPDATE_INTERVAL)

    def _tick(self):
        # fetch mid prices
        prices = {}
        for sym in self.allowlist[:12]:
            try:
                bt = self.public.book_ticker(sym)
                bid = float(bt.get("bidPrice", 0) or 0)
                ask = float(bt.get("askPrice", 0) or 0)
                if bid > 0 and ask > 0:
                    prices[sym] = (bid + ask) / 2.0
            except Exception:
                continue
        if prices:
            self.current_prices = prices
        # paper PnL
        self.paper_wallet.mark_to_market(self.current_prices)
        closed = self.paper_wallet.check_stops(self.current_prices)
        if closed:
            self.log_message(f"Paper stops hit: {', '.join(closed)}")

        # display aggregates
        self.pnl = float(self.paper_wallet.pnl_unreal)
        self.balance = float(self.paper_wallet.balance_usdt)

    # ── clients / adapters ─────────────────────────────────────────
    def _disconnect_clients(self):
        self.spot = None
        self.margin = None
        self.futures_algo = None
        self.pybinance = None

    def _ensure_clients(self):
        # Paper needs nothing.
        if self.trade_mode == "PAPER":
            return
        if not self.binance_key or not self.binance_secret:
            raise RuntimeError("Missing Binance keys. Configure first.")

        self.spot = SpotREST(self.binance_key, self.binance_secret, self.http)
        self.margin = MarginREST(self.binance_key, self.binance_secret, self.http)

        if self.trade_mode in ("FUTURES_TESTNET", "FUTURES_MAINNET"):
            testnet = self.trade_mode == "FUTURES_TESTNET"
            self.futures_algo = FuturesAlgoREST(self.binance_key, self.binance_secret, self.http, testnet=testnet)
            if HAS_PYBINANCE:
                # python-binance can be pointed to testnet via Client.FUTURES_URL
                self.pybinance = PyBinanceClient(self.binance_key, self.binance_secret, testnet=testnet)
                if testnet:
                    try:
                        self.pybinance.FUTURES_URL = FAPI_TEST
                    except Exception:
                        pass

    def _adapter(self) -> AdapterBase:
        self.symbols.load()
        if self.trade_mode == "PAPER":
            return PaperAdapter(self.paper_wallet, self.symbols)
        if self.trade_mode == "SPOT":
            return SpotAdapter(self.spot, self.symbols)
        if self.trade_mode == "MARGIN_CROSS":
            return MarginAdapter(self.margin, self.symbols, isolated=False)
        if self.trade_mode == "MARGIN_ISOLATED":
            return MarginAdapter(self.margin, self.symbols, isolated=True)
        if self.trade_mode == "FUTURES_TESTNET":
            return FuturesAdapter(self.futures_algo, self.symbols, testnet=True, pybinance=self.pybinance)
        return FuturesAdapter(self.futures_algo, self.symbols, testnet=False, pybinance=self.pybinance)

    # ── actions ────────────────────────────────────────────────────
    def _refresh_positions(self):
        try:
            if self.trade_mode == "PAPER":
                if not self.paper_wallet.positions:
                    self.positions_label.text = "Sem posições abertas."
                    return
                lines = []
                for sym, p in self.paper_wallet.positions.items():
                    px = self.current_prices.get(sym, p.entry_price)
                    pnl = ((px - p.entry_price) if p.side == SIDE_BUY else (p.entry_price - px)) * p.qty
                    lines.append(f"[b]{sym}[/b] {p.side} qty={p.qty:.6f} entry={p.entry_price:.6f} px={px:.6f} pnl={pnl:.2f} stop={p.stop_price:.6f}")
                self.positions_label.text = "\n".join(lines)
                return
            self.positions_label.text = "Positions view: implement per-venue in multi-file v3.0."
        except Exception as e:
            self.positions_label.text = f"ERR: {e}"

    def _close_all_everything(self):
        try:
            ad = self._adapter()
            for sym in self.allowlist[:20]:
                try:
                    ad.cancel_all(sym)
                except Exception as e:
                    self.log_message(f"Cancel fail {sym}: {e}")
            if self.trade_mode == "PAPER":
                self.paper_wallet.positions = {}
            self.log_message("Cancel/close-all executed.")
        except Exception as e:
            self.log_message(f"[ERR] close-all: {e}")

    # ── UI update ───────────────────────────────────────────────────
    def update_ui(self, _dt):
        try:
            # show first symbol price
            sym = self.allowlist[0] if self.allowlist else "—"
            px = self.current_prices.get(sym, 0.0)
            self.price_label.text = f"Preço ({sym}): {px:.6f}" if px else f"Preço ({sym}): --"
            self.pnl_label.text = f"PnL: {self.pnl:.2f}"
            self.balance_label.text = f"Saldo: {self.balance:.2f}"
            self.signal_label.text = f"Sinal: {self.last_signal}"

            base = max(self.balance, 1.0)
            pct = (self.pnl / base) * 100.0
            self.pnl_bar.value = max(0, min(200, 100 + pct))

            self.logs_label.text = "\n".join(self.log_lines)
        except Exception:
            pass

    # ── logging ────────────────────────────────────────────────────
    def log_message(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log_lines.append(line)
        app_logger.info(line)
        if HAS_PLYER and ("ERR" in msg or "error" in msg.lower()):
            try:
                notification.notify(title="WhaleHunter", message=msg)
            except Exception:
                pass

class WhaleHunterApp(App):
    def build(self):
        return WhaleHunterMobile()

if __name__ == "__main__":
    WhaleHunterApp().run()
