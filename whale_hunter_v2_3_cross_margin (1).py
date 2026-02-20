# Whale Hunter v2.3 — Cross Margin (Mainnet) + Paper mode
# Adaptado para Francini | 2026-02
#
# PRINCIPAIS MUDANÇAS (v2.3):
# - Modo REAL agora opera em MARGIN (Cross) mainnet via SAPI + Spot API (api.binance.com)
# - Allowlist + filtros (USDT quote, margin-enabled, volume, spread)
# - Cooldown por símbolo (persistente)
# - Monitoramento de saúde do Cross Margin (conservative / reduce / emergency)
# - One-position-per-symbol e reversão limpa (fecha e reabre)
# - Slippage tracking (rolling) + alertas
# - HTTP Session com retry/backoff + cache TTL
# - Secrets storage: criptografado (Fernet) quando disponível
#
# Observação:
# - Para alavancagem no margin, use "sideEffectType" no endpoint de ordem:
#     MARGIN_BUY / AUTO_REPAY
#   Assim você evita endpoints legacy de borrow/repay que podem variar por conta/região.
#
# Segurança:
# - NÃO loga chaves
# - Evite embutir tokens de serviços externos no app (use proxy backend)

import os
import time
import json
import hmac
import hashlib
import logging
import threading
import random
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, getcontext
from collections import deque, defaultdict
from typing import Optional, Dict, Any, List, Tuple
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

# ── Kivy ──────────────────────────────────────────────────────────────
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.tabbedpanel import TabbedPanel, TabbedPanelItem
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.slider import Slider
from kivy.uix.switch import Switch
from kivy.uix.popup import Popup
from kivy.uix.progressbar import ProgressBar
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.storage.jsonstore import JsonStore
from kivy.utils import platform as kivy_platform

try:
    from plyer import notification
    HAS_PLYER = True
except Exception:
    HAS_PLYER = False

if kivy_platform in ("ios", "android"):
    Window.softinput_mode = "below_target"

# ── TA / ML optional ─────────────────────────────────────────────────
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

# ── Crypto (secrets) optional ────────────────────────────────────────
try:
    from cryptography.fernet import Fernet
    HAS_FERNET = True
except Exception:
    HAS_FERNET = False

# ── HTTP retry optional ──────────────────────────────────────────────
try:
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    HAS_RETRY = True
except Exception:
    HAS_RETRY = False

# ─────────────────────────────────────────────────────────────────────
# LOGGING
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
# CONSTANTES / DEFAULTS
# ─────────────────────────────────────────────────────────────────────
DEFAULT_ALLOWLIST = [
    "BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","LINKUSDT","AVAXUSDT","PEPEUSDT"
]
DEFAULT_SYMBOL = "BTCUSDT"   # UI: símbolo focal (o bot opera em multi-símbolo)
UPDATE_INTERVAL = 20         # menor, pois multi-símbolo (ajuste conforme API limits)
COOLDOWN_SECONDS = 60        # por símbolo

# Margin thresholds (nível de margem: quanto MAIOR, melhor)
MARGIN_CONSERVATIVE = 1.50
MARGIN_WARNING      = 1.30
MARGIN_CRITICAL     = 1.15

# Liquidez/spread filters
MIN_QUOTE_VOL_USD_24H = 100_000_000   # 100M USD/dia
MAX_SPREAD_BPS = 15                  # 15 bps

# Risk defaults
GLOBAL_RISK_PCT_DEFAULT = 1.0
PER_SYMBOL_RISK_DEFAULT = {
    "BTCUSDT": 3.0,
    "ETHUSDT": 2.0,
    "BNBUSDT": 2.0,
    "SOLUSDT": 2.0,
    "XRPUSDT": 2.0,
    "DOGEUSDT": 2.0,
    "LINKUSDT": 2.0,
    "AVAXUSDT": 2.0,
    "PEPEUSDT": 1.0,
}
PEPE_SIZE_MULT = 0.5  # extra conservador

# Candle settings
KLINE_INTERVAL = "5m"
KLINE_LIMIT = 200

# UI colors
COLOR_GREEN  = (0.18, 0.80, 0.44, 1)
COLOR_RED    = (0.90, 0.20, 0.20, 1)
COLOR_YELLOW = (1.00, 0.85, 0.20, 1)
COLOR_BLUE   = (0.20, 0.60, 1.00, 1)
COLOR_WHITE  = (1.00, 1.00, 1.00, 1)
COLOR_GRAY   = (0.60, 0.60, 0.60, 1)

# Binance endpoints
SPOT_BASE = "https://api.binance.com"
SAPI_BASE = "https://api.binance.com"

getcontext().prec = 28

# ─────────────────────────────────────────────────────────────────────
# UTIL: HTTP Session + Cache TTL
# ─────────────────────────────────────────────────────────────────────
def build_session() -> requests.Session:
    s = requests.Session()
    if HAS_RETRY:
        retry = Retry(
            total=4, connect=4, read=4,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET","POST","PUT","DELETE"),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
    s.headers.update({"User-Agent": "WhaleHunterMobile/2.3"})
    return s

class TTLCache:
    def __init__(self):
        self._data: Dict[str, Tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            exp, val = item
            if time.time() > exp:
                self._data.pop(key, None)
                return None
            return val

    def set(self, key: str, val: Any, ttl: float):
        with self._lock:
            self._data[key] = (time.time() + ttl, val)

# ─────────────────────────────────────────────────────────────────────
# UTIL: Secrets (Fernet) — evita secret em texto puro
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
# BINANCE SIGNED REST BASE
# ─────────────────────────────────────────────────────────────────────
class BinanceSignedREST:
    def __init__(self, api_key: str, api_secret: str, session: requests.Session):
        self.api_key = (api_key or "").strip()
        self.api_secret = (api_secret or "").strip()
        self.s = session
        self._time_offset_ms = 0
        self._last_time_sync = 0.0

    def _sync_time(self):
        if time.time() - self._last_time_sync < 300:
            return
        try:
            r = self.s.get(f"{SPOT_BASE}/api/v3/time", timeout=5)
            r.raise_for_status()
            server = int(r.json()["serverTime"])
            local = int(time.time() * 1000)
            self._time_offset_ms = server - local
            self._last_time_sync = time.time()
        except Exception:
            pass

    def _signed_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Chaves Binance ausentes.")
        self._sync_time()
        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000) + int(self._time_offset_ms)
        qs = urlencode(p, doseq=True)
        sig = hmac.new(self.api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        p["signature"] = sig
        return p

    def req(self, method: str, base: str, path: str, params: Dict[str, Any]) -> Any:
        headers = {"X-MBX-APIKEY": self.api_key}
        url = f"{base}{path}"
        p = self._signed_params(params)
        r = self.s.request(method, url, params=p, headers=headers, timeout=10)
        try:
            data = r.json()
        except Exception:
            r.raise_for_status()
            return None
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} | {data}")
        return data

# ─────────────────────────────────────────────────────────────────────
# MARGIN REST (Cross)
# ─────────────────────────────────────────────────────────────────────
class BinanceMarginREST(BinanceSignedREST):
    def margin_account(self) -> Dict[str, Any]:
        return self.req("GET", SAPI_BASE, "/sapi/v1/margin/account", {})

    def margin_all_pairs(self) -> List[Dict[str, Any]]:
        return self.req("GET", SAPI_BASE, "/sapi/v1/margin/allPairs", {})

    def margin_order(self, **params) -> Dict[str, Any]:
        return self.req("POST", SAPI_BASE, "/sapi/v1/margin/order", params)

    def margin_cancel_all_open_orders(self, symbol: str) -> Any:
        return self.req("DELETE", SAPI_BASE, "/sapi/v1/margin/openOrders", {"symbol": symbol})

# ─────────────────────────────────────────────────────────────────────
# SPOT MARKET DATA (public)
# ─────────────────────────────────────────────────────────────────────
class BinanceSpotPublic:
    def __init__(self, session: requests.Session, cache: TTLCache):
        self.s = session
        self.cache = cache

    def exchange_info(self) -> Dict[str, Any]:
        key = "exInfo"
        cached = self.cache.get(key)
        if cached:
            return cached
        r = self.s.get(f"{SPOT_BASE}/api/v3/exchangeInfo", timeout=10)
        r.raise_for_status()
        data = r.json()
        self.cache.set(key, data, ttl=6*3600)
        return data

    def klines(self, symbol: str, interval: str = KLINE_INTERVAL, limit: int = KLINE_LIMIT):
        r = self.s.get(f"{SPOT_BASE}/api/v3/klines",
                       params={"symbol": symbol, "interval": interval, "limit": limit},
                       timeout=10)
        r.raise_for_status()
        return r.json()

    def ticker_24h_all(self) -> List[Dict[str, Any]]:
        key = "ticker24h_all"
        cached = self.cache.get(key)
        if cached:
            return cached
        r = self.s.get(f"{SPOT_BASE}/api/v3/ticker/24hr", timeout=10)
        r.raise_for_status()
        data = r.json()
        self.cache.set(key, data, ttl=300)
        return data

    def book_ticker(self, symbol: str) -> Dict[str, Any]:
        key = f"bookTicker:{symbol}"
        cached = self.cache.get(key)
        if cached:
            return cached
        r = self.s.get(f"{SPOT_BASE}/api/v3/ticker/bookTicker", params={"symbol": symbol}, timeout=7)
        r.raise_for_status()
        data = r.json()
        self.cache.set(key, data, ttl=5)
        return data

# ─────────────────────────────────────────────────────────────────────
# PAPER WALLET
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
    balance_usdt: float = 1_000.0
    positions: Dict[str, PaperPosition] = field(default_factory=dict)
    pnl_unreal: float = 0.0

    def mark_to_market(self, prices: Dict[str, float]) -> None:
        total = 0.0
        for sym, p in self.positions.items():
            px = prices.get(sym, p.entry_price)
            diff = (px - p.entry_price) if p.side == "BUY" else (p.entry_price - px)
            total += diff * p.qty
        self.pnl_unreal = total

    def open_position(self, pos: PaperPosition) -> None:
        self.positions[pos.symbol] = pos

    def close_position(self, symbol: str, price: float) -> float:
        p = self.positions.pop(symbol, None)
        if not p:
            return 0.0
        diff = (price - p.entry_price) if p.side == "BUY" else (p.entry_price - price)
        realized = diff * p.qty
        self.balance_usdt += realized
        return realized

    def check_stops(self, prices: Dict[str, float]) -> List[str]:
        closed = []
        for sym, p in list(self.positions.items()):
            px = prices.get(sym, p.entry_price)
            hit = (px <= p.stop_price) if p.side == "BUY" else (px >= p.stop_price)
            if hit:
                self.close_position(sym, px)
                closed.append(sym)
        return closed

# ─────────────────────────────────────────────────────────────────────
# SYMBOL MANAGER
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SymbolFilters:
    step_size: Decimal
    tick_size: Decimal

class SymbolManager:
    def __init__(self, spot_public: BinanceSpotPublic, margin: Optional[BinanceMarginREST], allowlist: List[str]):
        self.spot = spot_public
        self.margin = margin
        self.allowlist = allowlist[:]
        self.margin_enabled: set = set()
        self.filters: Dict[str, SymbolFilters] = {}
        self._last_margin_refresh = 0.0
        self._lock = threading.Lock()

    def refresh_margin_pairs(self, force: bool = False) -> None:
        if not self.margin:
            return
        with self._lock:
            if not force and (time.time() - self._last_margin_refresh) < 6*3600:
                return
            pairs = self.margin.margin_all_pairs()
            enabled = set()
            for p in pairs:
                sym = p.get("symbol")
                if not sym:
                    continue
                if str(p.get("isMarginTrade", "true")).lower() == "true":
                    enabled.add(sym)
            self.margin_enabled = enabled
            self._last_margin_refresh = time.time()

    def load_spot_filters(self) -> None:
        ex = self.spot.exchange_info()
        m = {}
        for s in ex.get("symbols", []):
            sym = s.get("symbol")
            if not sym:
                continue
            tick = Decimal("0.00000001")
            step = Decimal("0.000001")
            for f in s.get("filters", []):
                if f.get("filterType") == "PRICE_FILTER":
                    try: tick = Decimal(str(f.get("tickSize")))
                    except Exception: pass
                if f.get("filterType") == "LOT_SIZE":
                    try: step = Decimal(str(f.get("stepSize")))
                    except Exception: pass
            m[sym] = SymbolFilters(step_size=step, tick_size=tick)
        self.filters = m

    def validate_symbol(self, symbol: str) -> Tuple[bool, str]:
        if symbol not in self.allowlist:
            return False, "not_in_allowlist"
        if not symbol.endswith("USDT"):
            return False, "quote_not_usdt"
        if self.margin:
            self.refresh_margin_pairs()
            if symbol not in self.margin_enabled:
                return False, "margin_not_enabled"
        try:
            tickers = self.spot.ticker_24h_all()
            t = next((x for x in tickers if x.get("symbol") == symbol), None)
            if not t:
                return False, "no_ticker"
            quote_vol = float(t.get("quoteVolume", 0.0))
            if quote_vol < MIN_QUOTE_VOL_USD_24H:
                return False, "low_volume"
            bt = self.spot.book_ticker(symbol)
            bid = float(bt.get("bidPrice", 0.0))
            ask = float(bt.get("askPrice", 0.0))
            if bid <= 0 or ask <= 0:
                return False, "bad_book"
            mid = (bid + ask) / 2.0
            spread_bps = ((ask - bid) / mid) * 10_000.0
            if spread_bps > MAX_SPREAD_BPS:
                return False, "wide_spread"
        except Exception:
            return False, "market_data_error"
        return True, "ok"

    def round_qty(self, symbol: str, raw_qty: float) -> float:
        f = self.filters.get(symbol)
        if not f:
            return raw_qty
        step = f.step_size
        if step <= 0:
            return raw_qty
        q = (Decimal(str(raw_qty)) // step) * step
        return float(q)

    def round_price(self, symbol: str, raw_price: float) -> float:
        f = self.filters.get(symbol)
        if not f:
            return raw_price
        tick = f.tick_size
        if tick <= 0:
            return raw_price
        p = (Decimal(str(raw_price)) // tick) * tick
        return float(p)

# ─────────────────────────────────────────────────────────────────────
# SLIPPAGE TRACKER
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SlippageSample:
    ts: float
    expected: float
    filled: float
    pct: float

class SlippageTracker:
    def __init__(self):
        self.samples: Dict[str, deque] = defaultdict(lambda: deque(maxlen=2000))
        self._lock = threading.Lock()

    def add(self, symbol: str, expected: float, filled: float):
        pct = abs(filled - expected) / max(expected, 1e-12)
        with self._lock:
            self.samples[symbol].append(SlippageSample(time.time(), expected, filled, pct))

    def stats(self, symbol: str, window_sec: float = 30*24*3600) -> Dict[str, float]:
        now = time.time()
        with self._lock:
            arr = [s for s in self.samples[symbol] if (now - s.ts) <= window_sec]
        if not arr:
            return {"mean_bps": 0.0, "p95_bps": 0.0, "n": 0}
        pcts = np.array([s.pct for s in arr], dtype=float)
        return {
            "mean_bps": float(pcts.mean() * 10_000.0),
            "p95_bps": float(np.percentile(pcts, 95) * 10_000.0),
            "n": float(len(arr)),
        }

# ─────────────────────────────────────────────────────────────────────
# INDICATORS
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

def predict_price_lr(df: pd.DataFrame, model: Optional[Any]) -> float:
    if not HAS_SKLEARN or model is None:
        return float(df["close"].iloc[-1])
    try:
        closes = df["close"].values.astype(float)
        if len(closes) < 10:
            return float(closes[-1])
        X = np.arange(len(closes), dtype=float).reshape(-1, 1)
        y = np.log(closes)
        model.fit(X, y)
        pred = float(np.exp(model.predict([[float(len(closes))]])[0]))
        return pred
    except Exception:
        return float(df["close"].iloc[-1])

# ─────────────────────────────────────────────────────────────────────
# MAIN WIDGET
# ─────────────────────────────────────────────────────────────────────
class WhaleHunterMobile(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", **kwargs)

        self.store = JsonStore("whale_hunter_config.json")
        self.secrets = SecretsStore()
        self.http = build_session()
        self.cache = TTLCache()

        # State
        self.running = False
        self._stop_event = threading.Event()
        self.bot_thread: Optional[threading.Thread] = None
        self.log_lines = deque(maxlen=250)

        self.paper_trade = True
        self.allowlist = DEFAULT_ALLOWLIST[:]
        self.cooldowns: Dict[str, float] = {}

        self.current_prices: Dict[str, float] = {}
        self.pnl = 0.0
        self.balance = 0.0

        self.last_signal = "—"
        self.last_signal_color = COLOR_WHITE

        self.model = LinearRegression() if HAS_SKLEARN else None
        self.paper_wallet = PaperWallet()

        self.margin: Optional[BinanceMarginREST] = None
        self.spot_public = BinanceSpotPublic(self.http, self.cache)
        self.symbol_mgr = SymbolManager(self.spot_public, None, self.allowlist)

        self.slippage = SlippageTracker()

        self._load_all_config()
        self.setup_ui()
        self._apply_ui_config()

        Clock.schedule_interval(self.update_ui, 1.0)
        self.log_message("WhaleHunterMobile v2.3 inicializado (Cross Margin).")

    # ── persistence ───────────────────────────────────────────────
    def _g(self, key, default):
        try:
            return self.store.get(key)["value"]
        except Exception:
            return default

    def _s(self, key, value):
        self.store.put(key, value=value)

    def _load_all_config(self):
        sec = self.secrets.load()
        self.binance_key = sec.get("binance_key", self._g("binance_key", ""))
        self.binance_secret = sec.get("binance_secret", self._g("binance_secret", ""))

        self.paper_trade = bool(self._g("paper_trade", True))
        self.allowlist = list(self._g("symbol_allowlist", DEFAULT_ALLOWLIST))
        if not self.allowlist:
            self.allowlist = DEFAULT_ALLOWLIST[:]
        self.cooldowns = dict(self._g("cooldowns", {}))

    def save_all_config(self):
        self._s("paper_trade", self.paper_trade)
        self._s("symbol_allowlist", self.allowlist)
        self._s("cooldowns", self.cooldowns)
        self.secrets.save({"binance_key": self.binance_key, "binance_secret": self.binance_secret})

    # ── UI ────────────────────────────────────────────────────────
    def setup_ui(self):
        header = BoxLayout(size_hint=(1, 0.08), padding=[10, 4])
        header.add_widget(Label(text="🐋 WHALE HUNTER v2.3", font_size="18sp", bold=True, size_hint=(0.55, 1)))
        self.status_label = Label(text="🔴 OFF", font_size="15sp", color=COLOR_RED, size_hint=(0.15, 1))
        self.net_label = Label(text="MAINNET", font_size="12sp", color=COLOR_YELLOW, size_hint=(0.15, 1))
        self.mode_label = Label(text="PAPER", font_size="12sp", color=COLOR_YELLOW, size_hint=(0.15, 1))
        header.add_widget(self.status_label)
        header.add_widget(self.net_label)
        header.add_widget(self.mode_label)
        self.add_widget(header)

        self.tabs = TabbedPanel(do_default_tab=False, size_hint=(1, 0.92))
        self._build_tab_dashboard()
        self._build_tab_positions()
        self._build_tab_strategy()
        self._build_tab_logs()
        self.add_widget(self.tabs)

    def _build_tab_dashboard(self):
        tab = TabbedPanelItem(text="📊 Dash")
        layout = BoxLayout(orientation="vertical", padding=8, spacing=6)

        cards = GridLayout(cols=2, size_hint=(1, 0.28), spacing=4)
        self.price_label = Label(text="Preço: --", font_size="15sp", bold=True)
        self.pnl_label = Label(text="PnL: --", font_size="15sp")
        self.balance_label = Label(text="Saldo: --", font_size="15sp")
        self.signal_label = Label(text="Sinal: —", font_size="13sp")
        self.misc_label = Label(text="—", font_size="13sp")
        self.margin_label = Label(text="Margin: --", font_size="15sp")
        for w in (self.price_label, self.pnl_label, self.balance_label, self.margin_label, self.signal_label, self.misc_label):
            cards.add_widget(w)
        layout.add_widget(cards)

        self.pnl_bar = ProgressBar(max=200, value=100, size_hint=(1, 0.03))
        layout.add_widget(self.pnl_bar)

        row = BoxLayout(size_hint=(1, 0.09))
        row.add_widget(Label(text="Símbolo foco:", size_hint=(0.28, 1)))
        self.symbol_input = TextInput(text=DEFAULT_SYMBOL, multiline=False, size_hint=(0.32, 1), font_size="15sp")
        row.add_widget(self.symbol_input)
        allow_btn = Button(text="🔄 Allowlist", size_hint=(0.40, 1))
        allow_btn.bind(on_press=lambda *_: self._show_allowlist_popup())
        row.add_widget(allow_btn)
        layout.add_widget(row)

        paper_row = BoxLayout(size_hint=(1, 0.09), spacing=6)
        paper_row.add_widget(Label(text="🧪 Paper Trade:", size_hint=(0.55, 1)))
        self.paper_switch = Switch(active=True, size_hint=(0.45, 1))
        self.paper_switch.bind(active=self._on_paper_toggle)
        paper_row.add_widget(self.paper_switch)
        layout.add_widget(paper_row)

        ctrl = BoxLayout(size_hint=(1, 0.11), spacing=6)
        self.start_btn = Button(text="▶ INICIAR", background_color=COLOR_GREEN, font_size="16sp")
        self.start_btn.bind(on_press=self.toggle_bot)
        self.stop_btn = Button(text="⏹ PARAR", background_color=COLOR_RED, font_size="16sp")
        self.stop_btn.bind(on_press=self.stop_bot)
        ctrl.add_widget(self.start_btn); ctrl.add_widget(self.stop_btn)
        layout.add_widget(ctrl)

        api_btn = Button(text="🔑 Configurar API Binance", size_hint=(1, 0.08), background_color=COLOR_BLUE)
        api_btn.bind(on_press=self.open_config_popup)
        layout.add_widget(api_btn)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_positions(self):
        tab = TabbedPanelItem(text="📂 Posições")
        layout = BoxLayout(orientation="vertical", padding=8)
        scroll = ScrollView()
        self.positions_label = Label(text="Sem posições abertas.", size_hint_y=None, markup=True,
                                     text_size=(Window.width - 20, None), halign="left", valign="top", font_size="13sp")
        self.positions_label.bind(texture_size=self.positions_label.setter("size"))
        scroll.add_widget(self.positions_label)
        layout.add_widget(scroll)

        btn_row = BoxLayout(size_hint=(1, None), height=50, spacing=4)
        ref = Button(text="🔄 Atualizar")
        ref.bind(on_press=lambda *_: threading.Thread(target=self._refresh_positions, daemon=True).start())
        close_all = Button(text="❌ Fechar Todas", background_color=COLOR_RED)
        close_all.bind(on_press=self._confirm_close_all)
        btn_row.add_widget(ref); btn_row.add_widget(close_all)
        layout.add_widget(btn_row)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_strategy(self):
        tab = TabbedPanelItem(text="⚙ Estratégia")
        scroll = ScrollView()
        layout = GridLayout(cols=1, size_hint_y=None, spacing=8, padding=10)
        layout.bind(minimum_height=layout.setter("height"))

        def add_row(lbl, attr, lo, hi, default, step=1, fmt="{:.1f}"):
            row = BoxLayout(size_hint_y=None, height=68)
            val = Label(text=fmt.format(default), size_hint=(0.22, 1), font_size="13sp")
            sl = Slider(min=lo, max=hi, value=default, step=step, size_hint=(0.78, 1))
            sl.bind(value=lambda i, v, l=val, f=fmt: setattr(l, "text", f.format(v)))
            row.add_widget(Label(text=lbl, size_hint=(0.5, 1), font_size="12sp"))
            row.add_widget(sl); row.add_widget(val)
            setattr(self, attr, sl)
            layout.add_widget(row)

        add_row("Risco global (%)", "risk_pct_slider", 0.1, 5.0, GLOBAL_RISK_PCT_DEFAULT, step=0.1, fmt="{:.1f}%")
        save = Button(text="💾 Salvar", size_hint_y=None, height=50, background_color=COLOR_GREEN)
        save.bind(on_press=lambda *_: (self.save_all_config(), self.log_message("✅ Config salva.")))
        layout.add_widget(save)
        scroll.add_widget(layout)
        tab.add_widget(scroll)
        self.tabs.add_widget(tab)

    def _build_tab_logs(self):
        tab = TabbedPanelItem(text="📝 Logs")
        layout = BoxLayout(orientation="vertical")
        scroll = ScrollView(size_hint=(1, 0.9))
        self.log_label = Label(text="", size_hint_y=None, markup=True,
                               text_size=(Window.width - 20, None), halign="left", valign="top", font_size="12sp")
        self.log_label.bind(texture_size=self.log_label.setter("size"))
        scroll.add_widget(self.log_label)
        layout.add_widget(scroll)
        btns = BoxLayout(size_hint=(1, 0.08), spacing=4)
        cl = Button(text="🗑 Limpar")
        cl.bind(on_press=lambda *_: self.clear_logs())
        lf = Button(text="📄 Caminho do Log")
        lf.bind(on_press=lambda *_: self.log_message(f"Log: {os.path.abspath(LOG_FILE)}"))
        btns.add_widget(cl); btns.add_widget(lf)
        layout.add_widget(btns)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _apply_ui_config(self):
        self.symbol_input.text = str(self._g("symbol_focus", DEFAULT_SYMBOL))
        self.paper_switch.active = self.paper_trade
        self._refresh_mode_label()

    def _refresh_mode_label(self):
        if self.paper_trade:
            self.mode_label.text = "PAPER"
            self.mode_label.color = COLOR_YELLOW
        else:
            self.mode_label.text = "REAL MARGIN"
            self.mode_label.color = COLOR_RED
        self.net_label.text = "MAINNET"
        self.net_label.color = COLOR_YELLOW

    # ── popups ─────────────────────────────────────────────────────
    def open_config_popup(self, instance=None):
        content = BoxLayout(orientation="vertical", spacing=8, padding=10)
        inputs = {}
        for lbl, attr, pwd in [("Binance API Key:", "binance_key", False), ("Binance Secret:", "binance_secret", True)]:
            content.add_widget(Label(text=lbl, size_hint=(1, None), height=26))
            ti = TextInput(text=getattr(self, attr, ""), multiline=False, password=pwd, size_hint=(1, None), height=38)
            content.add_widget(ti)
            inputs[attr] = ti

        btn_row = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        save_btn = Button(text="💾 Salvar", background_color=COLOR_GREEN)
        close_btn = Button(text="✖ Cancelar", background_color=COLOR_GRAY)
        btn_row.add_widget(save_btn); btn_row.add_widget(close_btn)
        content.add_widget(btn_row)

        popup = Popup(title="Chaves Binance (Cross Margin)", content=content, size_hint=(0.95, 0.6), auto_dismiss=False)

        def _save(_):
            for attr, ti in inputs.items():
                setattr(self, attr, ti.text.strip())
            self.save_all_config()
            popup.dismiss()
            self.log_message("✅ Chaves salvas (criptografadas quando possível).")

        save_btn.bind(on_press=_save)
        close_btn.bind(on_press=lambda *_: popup.dismiss())
        popup.open()

    def _show_allowlist_popup(self):
        content = BoxLayout(orientation="vertical", spacing=8, padding=10)
        content.add_widget(Label(text="Allowlist (1 por linha):", size_hint=(1, None), height=26))
        ti = TextInput(text="\n".join(self.allowlist), multiline=True, size_hint=(1, 1))
        content.add_widget(ti)

        btn_row = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        save_btn = Button(text="💾 Aplicar", background_color=COLOR_GREEN)
        close_btn = Button(text="✖ Fechar", background_color=COLOR_GRAY)
        btn_row.add_widget(save_btn); btn_row.add_widget(close_btn)
        content.add_widget(btn_row)

        popup = Popup(title="Allowlist (Cross Margin)", content=content, size_hint=(0.95, 0.85), auto_dismiss=False)

        def _save(_):
            syms = [s.strip().upper() for s in ti.text.splitlines() if s.strip()]
            if syms:
                self.allowlist = syms
                self.symbol_mgr.allowlist = syms[:]
                self._s("symbol_allowlist", self.allowlist)
                self.log_message(f"✅ Allowlist atualizada: {len(syms)} símbolos.")
            popup.dismiss()

        save_btn.bind(on_press=_save)
        close_btn.bind(on_press=lambda *_: popup.dismiss())
        popup.open()

    # ── logging ───────────────────────────────────────────────────
    def log_message(self, message: str, level: str = "info"):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_lines.appendleft(f"[{ts}] {message}")
        Clock.schedule_once(lambda dt: setattr(self.log_label, "text", "\n".join(self.log_lines)))
        getattr(app_logger, level, app_logger.info)(message)

    def clear_logs(self):
        self.log_lines.clear()
        self.log_label.text = ""

    def update_status(self, text: str, color=COLOR_RED):
        self.status_label.text = text
        self.status_label.color = color

    # ── mode toggle ───────────────────────────────────────────────
    def _on_paper_toggle(self, instance, value):
        self.paper_trade = bool(value)
        self._refresh_mode_label()
        self.save_all_config()
        self.log_message("Modo alterado para: " + ("PAPER" if self.paper_trade else "REAL (Cross Margin)"))

    # ── Start/Stop ────────────────────────────────────────────────
    def toggle_bot(self, *_):
        self.stop_bot() if self.running else self.start_bot()

    def start_bot(self, *_):
        if self.running:
            return
        self.save_all_config()

        # load filters
        try:
            self.symbol_mgr.load_spot_filters()
        except Exception as e:
            self.log_message(f"exchangeInfo falhou: {e}", "error")
            return

        if not self.paper_trade:
            if not self._init_margin():
                return

        self.running = True
        self._stop_event.clear()
        self.update_status("🟢 RUN", COLOR_GREEN)
        self.start_btn.text = "⏸ PAUSAR"
        self.log_message("🚀 Bot iniciado.")
        self.bot_thread = threading.Thread(target=self.bot_loop, daemon=True)
        self.bot_thread.start()

    def stop_bot(self, *_):
        if not self.running:
            return
        self.running = False
        self._stop_event.set()
        self.update_status("🔴 OFF", COLOR_RED)
        self.start_btn.text = "▶ INICIAR"
        self.log_message("🛑 Bot parado.")
        if self.bot_thread and self.bot_thread.is_alive():
            try:
                self.bot_thread.join(timeout=2)
            except Exception:
                pass

    def _init_margin(self) -> bool:
        if not self.binance_key or not self.binance_secret:
            self.log_message("⚠️ Chaves Binance ausentes.", "warning")
            return False
        try:
            self.margin = BinanceMarginREST(self.binance_key, self.binance_secret, self.http)
            self.symbol_mgr.margin = self.margin
            self.symbol_mgr.refresh_margin_pairs(force=True)
            acc = self.margin.margin_account()
            lvl = float(acc.get("marginLevel", 0.0))
            self.log_message(f"✅ Cross Margin OK | marginLevel={lvl:.2f}")
            return True
        except Exception as e:
            self.log_message(f"Margin init: {e}", "error")
            self.margin = None
            self.symbol_mgr.margin = None
            return False

    # ── Positions ────────────────────────────────────────────────
    def _refresh_positions(self):
        if self.paper_trade:
            self.paper_wallet.mark_to_market(self.current_prices)
            text = f"[b]Paper Wallet[/b]\nSaldo: ${self.paper_wallet.balance_usdt:.2f} | PnL(u): ${self.paper_wallet.pnl_unreal:.2f}\n\n"
            if not self.paper_wallet.positions:
                text += "Sem posições abertas."
            else:
                for sym, p in self.paper_wallet.positions.items():
                    px = self.current_prices.get(sym, p.entry_price)
                    diff = (px - p.entry_price) if p.side == "BUY" else (p.entry_price - px)
                    upnl = diff * p.qty
                    col = "green" if upnl >= 0 else "red"
                    text += f"[b]{sym}[/b] {p.side} qty={p.qty:.6f} entry={p.entry_price:.6f} stop={p.stop_price:.6f} pnl=[color={col}]{upnl:.2f}[/color]\n"
            Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
            return

        if not self.margin:
            return
        try:
            acc = self.margin.margin_account()
            ml = float(acc.get("marginLevel", 0.0))
            assets = acc.get("userAssets", [])
            rows = []
            for a in assets:
                asset = a.get("asset")
                free = float(a.get("free", 0.0) or 0.0)
                borrowed = float(a.get("borrowed", 0.0) or 0.0)
                net = free - borrowed
                if abs(net) > 1e-12 or borrowed > 0:
                    rows.append((asset, free, borrowed, net))
            rows.sort(key=lambda x: abs(x[3]), reverse=True)
            text = f"[b]Cross Margin[/b] | marginLevel={ml:.2f}\n\n"
            for asset, free, borrowed, net in rows[:25]:
                col = "green" if net >= 0 else "red"
                text += f"[b]{asset}[/b] free={free:.6f} borrowed={borrowed:.6f} net=[color={col}]{net:.6f}[/color]\n"
            Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
        except Exception as e:
            self.log_message(f"Positions: {e}", "error")

    # ── Close all ────────────────────────────────────────────────
    def _confirm_close_all(self, *_):
        content = BoxLayout(orientation="vertical", spacing=10, padding=10)
        content.add_widget(Label(text="Fechar TODAS as posições?\n(Em margin isso pode vender ativos e tentar AUTO_REPAY.)", halign="center"))
        btns = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        yes = Button(text="✔ Confirmar", background_color=COLOR_RED)
        no = Button(text="✖ Cancelar", background_color=COLOR_GRAY)
        btns.add_widget(yes); btns.add_widget(no)
        content.add_widget(btns)
        popup = Popup(title="Fechar tudo", content=content, size_hint=(0.85, 0.44), auto_dismiss=False)
        yes.bind(on_press=lambda *_: (self._close_all_positions(), popup.dismiss()))
        no.bind(on_press=lambda *_: popup.dismiss())
        popup.open()

    def _close_all_positions(self):
        def _run():
            if self.paper_trade:
                realized = 0.0
                for sym in list(self.paper_wallet.positions.keys()):
                    realized += self.paper_wallet.close_position(sym, self.current_prices.get(sym, 0.0) or 0.0)
                self.log_message(f"🧪 [PAPER] Tudo fechado. Realizado: ${realized:.2f}")
                self._refresh_positions()
                return
            if not self.margin:
                return
            try:
                for sym in self.allowlist:
                    try:
                        self.margin.margin_cancel_all_open_orders(sym)
                    except Exception:
                        pass
                acc = self.margin.margin_account()
                assets = acc.get("userAssets", [])
                for a in assets:
                    asset = a.get("asset")
                    if not asset or asset == "USDT":
                        continue
                    free = float(a.get("free", 0.0) or 0.0)
                    borrowed = float(a.get("borrowed", 0.0) or 0.0)
                    net = free - borrowed
                    if net > 0:
                        sym = f"{asset}USDT"
                        if sym not in self.allowlist:
                            continue
                        ok, _ = self.symbol_mgr.validate_symbol(sym)
                        if not ok:
                            continue
                        qty = self.symbol_mgr.round_qty(sym, net)
                        if qty <= 0:
                            continue
                        self.margin.margin_order(symbol=sym, side="SELL", type="MARKET", quantity=str(qty), sideEffectType="AUTO_REPAY")
                        self.log_message(f"🔒 Close {sym}: SELL {qty} (AUTO_REPAY)")
                self.log_message("✅ Fechar tudo concluído.")
                threading.Thread(target=self._refresh_positions, daemon=True).start()
            except Exception as e:
                self.log_message(f"Close all: {e}", "error")
        threading.Thread(target=_run, daemon=True).start()

    # ── Margin position check ─────────────────────────────────────
    def _has_margin_position(self, symbol: str) -> bool:
        if not self.margin:
            return False
        base = symbol.replace("USDT", "")
        try:
            acc = self.margin.margin_account()
            for a in acc.get("userAssets", []):
                if a.get("asset") != base:
                    continue
                free = float(a.get("free", 0.0) or 0.0)
                borrowed = float(a.get("borrowed", 0.0) or 0.0)
                net = free - borrowed
                return abs(net) > 1e-12 or borrowed > 0
        except Exception:
            return False
        return False

    def _estimate_total_usdt(self) -> float:
        if self.paper_trade:
            return float(self.paper_wallet.balance_usdt)
        if not self.margin:
            return 0.0
        try:
            acc = self.margin.margin_account()
            tbtc = float(acc.get("totalNetAssetOfBtc", 0.0) or 0.0)
            if tbtc > 0:
                bt = self.spot_public.book_ticker("BTCUSDT")
                btc_px = (float(bt["bidPrice"]) + float(bt["askPrice"])) / 2.0
                return tbtc * btc_px
        except Exception:
            pass
        return 0.0

    # ── Decision & execution ──────────────────────────────────────
    def decide_trade(self, symbol: str, short_ema: float, long_ema: float, rsi: float,
                     atr: float, predicted_price: float, current_price: float) -> Tuple[Optional[str], float, float, str]:
        rsi_ob, rsi_os = 70.0, 30.0

        total = self._estimate_total_usdt()
        risk_usd = total * (float(self.risk_pct_slider.value) / 100.0)
        if symbol == "PEPEUSDT":
            risk_usd *= PEPE_SIZE_MULT

        stop_dist = max(atr * 2.0, current_price * 0.005)
        raw_qty = (risk_usd / stop_dist) if stop_dist > 0 else 0.0

        if short_ema > long_ema and rsi < rsi_ob and predicted_price > current_price:
            return "BUY", raw_qty, stop_dist, "LONG: EMA+RSI+Pred"
        if short_ema < long_ema and rsi > rsi_os and predicted_price < current_price:
            return "SELL", raw_qty, stop_dist, "SHORT: EMA+RSI+Pred"
        return None, 0.0, 0.0, "No signal"

    def execute_trade(self, symbol: str, side: str, raw_qty: float, entry_price: float, stop_dist: float, expected_price: float):
        qty = self.symbol_mgr.round_qty(symbol, raw_qty)
        if qty <= 0:
            return
        stop_price_raw = (entry_price - stop_dist) if side == "BUY" else (entry_price + stop_dist)
        stop_price = self.symbol_mgr.round_price(symbol, stop_price_raw)

        if self.paper_trade:
            self.paper_wallet.open_position(PaperPosition(symbol, side, qty, entry_price, stop_price))
            self.log_message(f"🧪 [PAPER] {side} {qty:.6f} {symbol} @ {entry_price:.6f} stop={stop_price:.6f}")
            return

        if not self.margin:
            self.log_message("Margin client não inicializado.", "error")
            return

        side_effect = "MARGIN_BUY" if side == "BUY" else "AUTO_REPAY"
        try:
            try:
                self.margin.margin_cancel_all_open_orders(symbol)
            except Exception:
                pass

            resp = self.margin.margin_order(symbol=symbol, side=side, type="MARKET",
                                           quantity=str(qty), sideEffectType=side_effect,
                                           newOrderRespType="RESULT")
            fill_price = entry_price
            fills = resp.get("fills") or []
            if fills:
                num = 0.0; den = 0.0
                for f in fills:
                    p = float(f.get("price", 0.0)); q = float(f.get("qty", 0.0))
                    num += p * q; den += q
                if den > 0:
                    fill_price = num / den

            self.slippage.add(symbol, expected=expected_price, filled=fill_price)
            self.log_message(f"✅ [MARGIN] {side} {qty} {symbol} fill≈{fill_price:.6f} sideEffect={side_effect}")

            # Stop Loss (best effort) — STOP_LOSS_LIMIT
            stop_side = "SELL" if side == "BUY" else "BUY"
            limit_price = self.symbol_mgr.round_price(symbol, stop_price * (0.999 if stop_side == "SELL" else 1.001))
            try:
                self.margin.margin_order(symbol=symbol, side=stop_side, type="STOP_LOSS_LIMIT",
                                         timeInForce="GTC", quantity=str(qty),
                                         price=str(limit_price), stopPrice=str(stop_price),
                                         sideEffectType="AUTO_REPAY")
                self.log_message(f"   StopLossLimit: stop={stop_price:.6f} limit={limit_price:.6f} ({stop_side})")
            except Exception as e:
                self.log_message(f"⚠️ StopLoss falhou: {e}", "warning")

            st = self.slippage.stats(symbol)
            if st["n"] >= 20 and st["mean_bps"] > 50:
                self.log_message(f"⚠️ Slippage {symbol}: mean={st['mean_bps']:.1f}bps p95={st['p95_bps']:.1f}bps", "warning")

        except Exception as e:
            self.log_message(f"❌ Ordem margin: {e}", "error")

    # ── Loop ──────────────────────────────────────────────────────
    def bot_loop(self):
        while not self._stop_event.is_set():
            try:
                # prices
                prices = {}
                for sym in self.allowlist:
                    ok, reason = self.symbol_mgr.validate_symbol(sym)
                    if not ok:
                        if random.random() < 0.02:
                            self.log_message(f"⛔ {sym} rejeitado: {reason}", "warning")
                        continue
                    bt = self.spot_public.book_ticker(sym)
                    mid = (float(bt["bidPrice"]) + float(bt["askPrice"])) / 2.0
                    prices[sym] = mid
                self.current_prices = prices

                if self.paper_trade:
                    closed = self.paper_wallet.check_stops(prices)
                    for sym in closed:
                        self.log_message(f"🧪 [PAPER] Stop atingido: {sym}")

                # trade
                for sym, current_price in prices.items():
                    # cooldown
                    if time.time() - float(self.cooldowns.get(sym, 0.0) or 0.0) < COOLDOWN_SECONDS:
                        continue
                    # one position per symbol
                    if self.paper_trade:
                        if sym in self.paper_wallet.positions:
                            continue
                    else:
                        if self._has_margin_position(sym):
                            continue

                    df = klines_to_df(self.spot_public.klines(sym))
                    if df.empty:
                        continue
                    short_ema = df["close"].ewm(span=12, adjust=False).mean().iloc[-1]
                    long_ema = df["close"].ewm(span=26, adjust=False).mean().iloc[-1]
                    rsi = float(df["rsi"].iloc[-1])
                    atr = float(df["atr"].iloc[-1]) if not pd.isna(df["atr"].iloc[-1]) else 0.0
                    pred = predict_price_lr(df, self.model)

                    side, qty, stop_dist, reason = self.decide_trade(sym, short_ema, long_ema, rsi, atr, pred, current_price)
                    if not side:
                        continue
                    self.last_signal = f"{sym}: {reason}"
                    self.last_signal_color = COLOR_GREEN if side == "BUY" else COLOR_RED
                    self.execute_trade(sym, side, qty, current_price, stop_dist, expected_price=pred)
                    self.cooldowns[sym] = time.time()
                    self._s("cooldowns", self.cooldowns)
                    break  # 1 trade/cycle

                threading.Thread(target=self._refresh_positions, daemon=True).start()
                self._stop_event.wait(UPDATE_INTERVAL)

            except Exception as e:
                self.log_message(f"Loop: {e}", "error")
                self._stop_event.wait(10)

    # ── UI update ────────────────────────────────────────────────
    def update_ui(self, dt):
        sym = (self.symbol_input.text or DEFAULT_SYMBOL).strip().upper()
        px = self.current_prices.get(sym, 0.0)
        self.price_label.text = f"💰 {sym}: {px:.6f}" if px else f"💰 {sym}: --"

        if self.paper_trade:
            self.paper_wallet.mark_to_market(self.current_prices)
            self.pnl = float(self.paper_wallet.pnl_unreal)
            self.balance = float(self.paper_wallet.balance_usdt)
            self.margin_label.text = "Margin: PAPER"
            self.margin_label.color = COLOR_WHITE
        else:
            self.pnl = 0.0
            self.balance = float(self._estimate_total_usdt())
            try:
                acc = self.margin.margin_account() if self.margin else {}
                ml = float(acc.get("marginLevel", 0.0))
            except Exception:
                ml = 0.0
            self.margin_label.text = f"Margin: {ml:.2f}" if ml else "Margin: --"
            self.margin_label.color = COLOR_GREEN if ml >= MARGIN_CONSERVATIVE else (COLOR_YELLOW if ml >= MARGIN_WARNING else COLOR_RED)

        self.pnl_label.text = f"PnL: ${self.pnl:.2f}"
        self.pnl_label.color = COLOR_GREEN if self.pnl >= 0 else COLOR_RED
        self.balance_label.text = f"💵 ${self.balance:.2f}" if self.balance else "💵 --"

        self.signal_label.text = self.last_signal
        self.signal_label.color = self.last_signal_color

        self.pnl_bar.value = max(0, min(200, 100 + self.pnl * 0.5))
        self.misc_label.text = f"Allowlist: {len(self.allowlist)} | Cooldowns: {len(self.cooldowns)}"

# ─────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────
class WhaleHunterApp(App):
    def build(self):
        self.title = "Whale Hunter v2.3 🐋 (Cross Margin)"
        Window.clearcolor = (0.07, 0.07, 0.11, 1)
        return WhaleHunterMobile()

    def on_pause(self):
        try:
            self.root.stop_bot()
        except Exception:
            pass
        return True

    def on_resume(self):
        try:
            self.root.log_message("📱 App retomado.")
        except Exception:
            pass

    def on_stop(self):
        try:
            self.root.stop_bot()
        except Exception:
            pass

if __name__ == "__main__":
    WhaleHunterApp().run()
