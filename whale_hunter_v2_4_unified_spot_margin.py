# Whale Hunter v2.4 — Unified PAPER + SPOT + MARGIN (CROSS/ISOLATED)
# Kivy mobile app (iPad/Android/Desktop)
#
# Notes:
# - SPOT: only supports LONG (BUY to open, SELL to close). No short-selling.
# - MARGIN: supports LONG/SHORT via Cross or Isolated margin (USDT-quoted symbols).
# - Uses Binance Spot public endpoints for prices, and signed endpoints for trading.
#
# Disclaimer: Trading code is risky. Use TEST/Small size first.

import threading
import time
import random
import os
import logging
import hmac
import hashlib
from urllib.parse import urlencode
from datetime import datetime
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import requests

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
# Constants
# ─────────────────────────────────────────────────────────────────────
TRADE_MODES = ("PAPER", "SPOT", "MARGIN_CROSS", "MARGIN_ISOLATED")

DEFAULT_ALLOWLIST = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT", "PEPEUSDT"]
PEPE_SIZE_MULT = 0.5

DEFAULT_LEVERAGE = 3  # only used as mental model; margin uses borrow mechanics not futures leverage
UPDATE_INTERVAL = 60  # seconds (multi-symbol)
COOLDOWN_SECONDS = 60
MIN_BALANCE_USDT = 10.0

# Margin safety thresholds
MARGIN_CONSERVATIVE = 1.5
MARGIN_WARNING = 1.3
MARGIN_CRITICAL = 1.15

# Trading logic
ATR_STOP_MULT = 2.0

COLOR_GREEN = (0.18, 0.80, 0.44, 1)
COLOR_RED = (0.90, 0.20, 0.20, 1)
COLOR_YELLOW = (1.00, 0.85, 0.20, 1)
COLOR_BLUE = (0.20, 0.60, 1.00, 1)
COLOR_WHITE = (1.00, 1.00, 1.00, 1)
COLOR_GRAY = (0.60, 0.60, 0.60, 1)

# Binance endpoints
API_BASE = "https://api.binance.com"
SAPI_BASE = "https://api.binance.com"  # signed margin endpoints live under same domain
FAPI_PUBLIC = "https://fapi.binance.com"

# ─────────────────────────────────────────────────────────────────────
# HTTP session with retry/backoff (mobile-friendly)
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
        s.mount("https://", adapter); s.mount("http://", adapter)
    return s

# ─────────────────────────────────────────────────────────────────────
# Binance signed REST base
# ─────────────────────────────────────────────────────────────────────
class BinanceSignedREST:
    def __init__(self, api_key: str, api_secret: str, session: requests.Session):
        self.api_key = (api_key or "").strip()
        self.api_secret = (api_secret or "").strip()
        self.s = session
        self._time_offset_ms = 0
        self._last_sync = 0.0

    def _sync_time(self):
        if time.time() - self._last_sync < 300:
            return
        try:
            r = self.s.get(f"{API_BASE}/api/v3/time", timeout=5)
            r.raise_for_status()
            server = int(r.json()["serverTime"])
            local = int(time.time() * 1000)
            self._time_offset_ms = server - local
            self._last_sync = time.time()
        except Exception:
            pass

    def _signed(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Chaves Binance ausentes.")
        self._sync_time()
        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000) + int(self._time_offset_ms)
        qs = urlencode(p, doseq=True)
        sig = hmac.new(self.api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        p["signature"] = sig
        return p

    def _req(self, method: str, url: str, params: Dict[str, Any]) -> Any:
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
# Spot (signed)
# ─────────────────────────────────────────────────────────────────────
class BinanceSpotREST(BinanceSignedREST):
    def account(self) -> Dict[str, Any]:
        return self._req("GET", f"{API_BASE}/api/v3/account", {})

    def new_order(self, **params) -> Dict[str, Any]:
        return self._req("POST", f"{API_BASE}/api/v3/order", params)

    def cancel_open_orders(self, symbol: str) -> Any:
        return self._req("DELETE", f"{API_BASE}/api/v3/openOrders", {"symbol": symbol})

    def new_oco(self, **params) -> Dict[str, Any]:
        # OCO supported on Spot for many symbols; will fail if unsupported.
        return self._req("POST", f"{API_BASE}/api/v3/order/oco", params)

# ─────────────────────────────────────────────────────────────────────
# Margin (signed) — Cross & Isolated
# ─────────────────────────────────────────────────────────────────────
class BinanceMarginREST(BinanceSignedREST):
    def account(self) -> Dict[str, Any]:
        return self._req("GET", f"{SAPI_BASE}/sapi/v1/margin/account", {})

    def isolated_account(self, symbols_csv: str) -> Dict[str, Any]:
        # symbols param expects CSV, e.g. "BTCUSDT,ETHUSDT"
        return self._req("GET", f"{SAPI_BASE}/sapi/v1/margin/isolated/account", {"symbols": symbols_csv})

    def all_pairs(self) -> List[Dict[str, Any]]:
        return self._req("GET", f"{SAPI_BASE}/sapi/v1/margin/allPairs", {})

    def isolated_all_pairs(self) -> List[Dict[str, Any]]:
        return self._req("GET", f"{SAPI_BASE}/sapi/v1/margin/isolated/allPairs", {})

    def order(self, **params) -> Dict[str, Any]:
        return self._req("POST", f"{SAPI_BASE}/sapi/v1/margin/order", params)

    def cancel_all_open_orders(self, symbol: str, is_isolated: bool = False) -> Any:
        p = {"symbol": symbol}
        if is_isolated:
            p["isIsolated"] = "TRUE"
        return self._req("DELETE", f"{SAPI_BASE}/sapi/v1/margin/openOrders", p)

# ─────────────────────────────────────────────────────────────────────
# Public market data (Spot/Futures)
# ─────────────────────────────────────────────────────────────────────
class BinancePublic:
    def __init__(self, session: requests.Session):
        self.s = session

    def exchange_info(self) -> Dict[str, Any]:
        r = self.s.get(f"{API_BASE}/api/v3/exchangeInfo", timeout=10)
        r.raise_for_status()
        return r.json()

    def book_ticker(self, symbol: str) -> Dict[str, Any]:
        r = self.s.get(f"{API_BASE}/api/v3/ticker/bookTicker", params={"symbol": symbol}, timeout=7)
        r.raise_for_status()
        return r.json()

    def klines_5m_futures(self, symbol: str, limit: int = 150) -> List:
        r = self.s.get(f"{FAPI_PUBLIC}/fapi/v1/klines", params={"symbol": symbol, "interval": "5m", "limit": limit}, timeout=12)
        r.raise_for_status()
        return r.json()

# ─────────────────────────────────────────────────────────────────────
# Symbol filters & rounding
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SymbolFilters:
    step: float = 1.0
    tick: float = 0.00000001
    min_qty: float = 0.0
    min_notional: float = 0.0

class SymbolManager:
    def __init__(self, public: BinancePublic):
        self.public = public
        self._filters: Dict[str, SymbolFilters] = {}
        self._last_load = 0.0

    def load(self, force: bool = False):
        if (not force) and (time.time() - self._last_load < 6 * 3600) and self._filters:
            return
        info = self.public.exchange_info()
        filt = {}
        for s in info.get("symbols", []):
            sym = s.get("symbol")
            if not sym:
                continue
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
            filt[sym] = sf
        self._filters = filt
        self._last_load = time.time()

    def filters(self, symbol: str) -> SymbolFilters:
        return self._filters.get(symbol, SymbolFilters())

    def round_qty(self, symbol: str, raw: float) -> float:
        sf = self.filters(symbol)
        step = float(sf.step or 1.0)
        if step <= 0:
            return float(raw)
        precision = max(0, int(round(-np.log10(step))))
        q = round(raw - (raw % step), precision)
        q = max(q, float(sf.min_qty or step))
        return q

    def round_price(self, symbol: str, raw: float) -> float:
        sf = self.filters(symbol)
        tick = float(sf.tick or 1e-8)
        if tick <= 0:
            return float(raw)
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

@dataclass
class PaperWallet:
    balance_usdt: float = 1000.0
    positions: Dict[str, PaperPosition] = field(default_factory=dict)
    pnl_unreal: float = 0.0

    def mark_to_market(self, prices: Dict[str, float]):
        total = 0.0
        for sym, p in self.positions.items():
            px = prices.get(sym, p.entry_price)
            diff = (px - p.entry_price) if p.side == "BUY" else (p.entry_price - px)
            total += diff * p.qty
        self.pnl_unreal = total

    def open_position(self, pos: PaperPosition):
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
        hit = []
        for sym, p in list(self.positions.items()):
            px = prices.get(sym, p.entry_price)
            if p.side == "BUY" and px <= p.stop_price:
                self.close_position(sym, px); hit.append(sym)
            if p.side == "SELL" and px >= p.stop_price:
                self.close_position(sym, px); hit.append(sym)
        return hit

# ─────────────────────────────────────────────────────────────────────
# Indicators
# ─────────────────────────────────────────────────────────────────────
def klines_to_df(klines) -> pd.DataFrame:
    cols = ["timestamp","open","high","low","close","volume",
            "close_time","quote_av","trades","tb_base_av","tb_quote_av","ignore"]
    df = pd.DataFrame(klines, columns=cols)
    for c in ("open","high","low","close","volume"):
        df[c] = pd.to_numeric(df[c])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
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
# Main widget
# ─────────────────────────────────────────────────────────────────────
class WhaleHunterMobile(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", **kwargs)
        self.store = JsonStore("whale_hunter_config.json")
        self.http = build_session()

        # clients
        self.public = BinancePublic(self.http)
        self.symbols = SymbolManager(self.public)
        self.spot: Optional[BinanceSpotREST] = None
        self.margin: Optional[BinanceMarginREST] = None

        # model
        self.model = LinearRegression() if HAS_SKLEARN else None

        # runtime
        self.running = False
        self._stop_event = threading.Event()
        self.bot_thread: Optional[threading.Thread] = None
        self.log_lines = deque(maxlen=240)

        # account / state
        self.trade_mode = self._g("trade_mode", "PAPER")
        if self.trade_mode not in TRADE_MODES:
            self.trade_mode = "PAPER"

        self.allowlist = self._g("allowlist", DEFAULT_ALLOWLIST)
        if not isinstance(self.allowlist, list) or not self.allowlist:
            self.allowlist = list(DEFAULT_ALLOWLIST)

        self.binance_key = self._g("binance_key", "")
        self.binance_secret = self._g("binance_secret", "")

        self.cooldowns: Dict[str, float] = self._g("cooldowns", {}) if isinstance(self._g("cooldowns", {}), dict) else {}
        self.current_prices: Dict[str, float] = {}
        self.pnl = 0.0
        self.balance = 0.0
        self.last_signal = "—"
        self.last_signal_color = COLOR_WHITE

        self.paper_wallet = PaperWallet(balance_usdt=float(self._g("paper_balance", 1000.0)))

        # margin health flags
        self.margin_conservative = False

        self.setup_ui()
        self._apply_ui_config()

        Clock.schedule_interval(self.update_ui, 1.0)
        app_logger.info("WhaleHunterMobile v2.4 inicializado.")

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
        self._s("ema_short", int(self.ema_short_slider.value))
        self._s("ema_long", int(self.ema_long_slider.value))
        self._s("paper_balance", float(self.paper_wallet.balance_usdt))
        self._s("cooldowns", self.cooldowns)

    # ── UI ────────────────────────────────────────────────────────
    def setup_ui(self):
        header = BoxLayout(size_hint=(1, 0.08), padding=[10, 4])
        header.add_widget(Label(text="🐋 WHALE HUNTER v2.4", font_size="18sp", bold=True, size_hint=(0.52, 1)))
        self.status_label = Label(text="🔴 OFF", font_size="15sp", color=COLOR_RED, size_hint=(0.18, 1))
        self.mode_label = Label(text=self.trade_mode, font_size="12sp", color=COLOR_YELLOW, size_hint=(0.30, 1))
        header.add_widget(self.status_label); header.add_widget(self.mode_label)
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
        self.positions_label = Label(text="—", size_hint_y=None, markup=True,
                                     text_size=(Window.width - 20, None),
                                     halign="left", valign="top", font_size="13sp")
        self.positions_label.bind(texture_size=self.positions_label.setter("size"))
        scroll.add_widget(self.positions_label)
        layout.add_widget(scroll)

        btns = BoxLayout(size_hint=(1, None), height=50, spacing=4)
        ref = Button(text="🔄 Atualizar")
        ref.bind(on_press=lambda *_: threading.Thread(target=self._refresh_positions, daemon=True).start())
        close_all = Button(text="❌ Fechar Tudo", background_color=COLOR_RED)
        close_all.bind(on_press=self._confirm_close_all)
        btns.add_widget(ref); btns.add_widget(close_all)
        layout.add_widget(btns)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_strategy(self):
        tab = TabbedPanelItem(text="⚙ Estratégia")
        scroll = ScrollView()
        layout = GridLayout(cols=1, size_hint_y=None, spacing=8, padding=10)
        layout.bind(minimum_height=layout.setter("height"))

        def add_row(lbl, attr, lo, hi, default, step=1, fmt="{:.0f}"):
            row = BoxLayout(size_hint_y=None, height=68)
            val = Label(text=fmt.format(default), size_hint=(0.22, 1), font_size="13sp")
            sl = Slider(min=lo, max=hi, value=default, step=step, size_hint=(0.78, 1))
            sl.bind(value=lambda i, v, l=val, f=fmt: setattr(l, "text", f.format(v)))
            row.add_widget(Label(text=lbl, size_hint=(0.5, 1), font_size="12sp"))
            row.add_widget(sl); row.add_widget(val)
            setattr(self, attr, sl)
            layout.add_widget(row)

        add_row("EMA Curta (span)", "ema_short_slider", 3, 50, int(self._g("ema_short", 12)))
        add_row("EMA Longa (span)", "ema_long_slider", 10, 200, int(self._g("ema_long", 26)))
        add_row("Risco por trade (%)", "risk_pct_slider", 0.1, 5.0, float(self._g("risk_pct", 1.0)), step=0.1, fmt="{:.1f}%")

        save = Button(text="💾 Salvar", size_hint_y=None, height=50, background_color=COLOR_GREEN)
        save.bind(on_press=lambda *_: (self._apply_allowlist_text(), self.save_all_config(), self.log_message("✅ Config salva.")))
        layout.add_widget(save)

        scroll.add_widget(layout)
        tab.add_widget(scroll)
        self.tabs.add_widget(tab)

    def _build_tab_logs(self):
        tab = TabbedPanelItem(text="📝 Logs")
        layout = BoxLayout(orientation="vertical")
        scroll = ScrollView(size_hint=(1, 0.9))
        self.log_label = Label(text="", size_hint_y=None, markup=True,
                               text_size=(Window.width - 20, None),
                               halign="left", valign="top", font_size="12sp")
        self.log_label.bind(texture_size=self.log_label.setter("size"))
        scroll.add_widget(self.log_label)
        layout.add_widget(scroll)
        btns = BoxLayout(size_hint=(1, 0.08), spacing=4)
        cl = Button(text="🗑 Limpar"); cl.bind(on_press=lambda *_: self.clear_logs())
        lf = Button(text="📄 Caminho do Log"); lf.bind(on_press=lambda *_: self.log_message(f"Log: {os.path.abspath(LOG_FILE)}"))
        btns.add_widget(cl); btns.add_widget(lf)
        layout.add_widget(btns)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _apply_ui_config(self):
        self.mode_spinner.text = self.trade_mode

    # ── Events ───────────────────────────────────────────────────
    def _on_mode_change(self, spinner, text):
        if text not in TRADE_MODES:
            return
        self.trade_mode = text
        self.mode_label.text = text
        self.mode_label.color = COLOR_YELLOW if text == "PAPER" else COLOR_RED
        self.save_all_config()
        self.log_message(f"Modo alterado para: {text}")

    def _apply_allowlist_text(self):
        raw = (self.allowlist_input.text or "").upper().replace(" ", "")
        arr = [s for s in raw.split(",") if s]
        if arr:
            self.allowlist = arr

    # ── Popups ───────────────────────────────────────────────────
    def open_config_popup(self, *_):
        content = BoxLayout(orientation="vertical", spacing=8, padding=10)
        fields = [("Binance API Key:", "binance_key", False), ("Binance Secret:", "binance_secret", True)]
        inputs = {}
        for lbl, attr, pwd in fields:
            content.add_widget(Label(text=lbl, size_hint=(1, None), height=26))
            ti = TextInput(text=getattr(self, attr, ""), multiline=False, password=pwd, size_hint=(1, None), height=38)
            content.add_widget(ti); inputs[attr] = ti
        btn_row = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        save_btn = Button(text="💾 Salvar", background_color=COLOR_GREEN)
        close_btn = Button(text="✖ Cancelar", background_color=COLOR_GRAY)
        btn_row.add_widget(save_btn); btn_row.add_widget(close_btn)
        content.add_widget(btn_row)

        popup = Popup(title="Chaves Binance", content=content, size_hint=(0.95, 0.55), auto_dismiss=False)

        def _save(*_):
            for attr, ti in inputs.items():
                setattr(self, attr, ti.text.strip())
            self.save_all_config()
            popup.dismiss()
            self.log_message("✅ Chaves salvas.")
        save_btn.bind(on_press=_save)
        close_btn.bind(on_press=lambda *_: popup.dismiss())
        popup.open()

    # ── Logging helpers ───────────────────────────────────────────
    def log_message(self, message: str, level: str = "info"):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_lines.appendleft(f"[{ts}] {message}")
        Clock.schedule_once(lambda dt: setattr(self.log_label, "text", "\n".join(self.log_lines)))
        getattr(app_logger, level, app_logger.info)(message)
        if level in ("error", "critical") and HAS_PLYER and kivy_platform in ("ios", "android"):
            try:
                notification.notify(title="Whale Hunter", message=message, timeout=5)
            except Exception:
                pass

    def clear_logs(self):
        self.log_lines.clear()
        self.log_label.text = ""

    def update_status(self, text: str, color=COLOR_RED):
        self.status_label.text = text
        self.status_label.color = color

    # ── Controls ─────────────────────────────────────────────────
    def toggle_bot(self, *_):
        self.stop_bot() if self.running else self.start_bot()

    def start_bot(self, *_):
        if self.running:
            return
        self._apply_allowlist_text()
        self.save_all_config()

        try:
            self.symbols.load(force=True)
        except Exception as e:
            self.log_message(f"exchangeInfo falhou: {e}", "error")
            return

        if self.trade_mode != "PAPER":
            if not self.binance_key or not self.binance_secret:
                self.log_message("⚠️ Informe API key/secret.", "warning")
                return

        # init clients according to mode
        self.spot = None
        self.margin = None
        try:
            if self.trade_mode == "SPOT":
                self.spot = BinanceSpotREST(self.binance_key, self.binance_secret, self.http)
            elif self.trade_mode in ("MARGIN_CROSS", "MARGIN_ISOLATED"):
                self.margin = BinanceMarginREST(self.binance_key, self.binance_secret, self.http)
        except Exception as e:
            self.log_message(f"Init clientes: {e}", "error")
            return

        # reset paper wallet if starting paper
        if self.trade_mode == "PAPER":
            self.paper_wallet = PaperWallet(balance_usdt=float(self.paper_wallet.balance_usdt))
            self.log_message(f"🧪 PAPER ativo | saldo=${self.paper_wallet.balance_usdt:.2f}")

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

    # ─────────────────────────────────────────────────────────────
    # Positions / balances
    # ─────────────────────────────────────────────────────────────
    def _spot_balance(self, asset: str) -> float:
        if not self.spot:
            return 0.0
        acc = self.spot.account()
        for b in acc.get("balances", []):
            if b.get("asset") == asset:
                return float(b.get("free", 0.0) or 0.0)
        return 0.0

    def _margin_level_cross(self) -> float:
        if not self.margin:
            return 0.0
        acc = self.margin.account()
        return float(acc.get("marginLevel", 0.0) or 0.0)

    def _margin_level_isolated_min(self) -> float:
        if not self.margin:
            return 0.0
        csv = ",".join([s for s in self.allowlist if s.endswith("USDT")][:10])
        if not csv:
            return 0.0
        data = self.margin.isolated_account(csv)
        # best-effort parse: assets list with marginLevel per pair
        vals = []
        for a in data.get("assets", []) or []:
            try:
                ml = float(a.get("marginLevel", 0.0) or 0.0)
                if ml > 0:
                    vals.append(ml)
            except Exception:
                pass
        return min(vals) if vals else 0.0

    def _refresh_positions(self):
        try:
            if self.trade_mode == "PAPER":
                self.paper_wallet.mark_to_market(self.current_prices)
                text = f"[b]PAPER[/b] saldo=${self.paper_wallet.balance_usdt:.2f} pnl(u)=${self.paper_wallet.pnl_unreal:.2f}\n\n"
                if not self.paper_wallet.positions:
                    text += "Sem posições."
                else:
                    for sym, p in self.paper_wallet.positions.items():
                        px = self.current_prices.get(sym, p.entry_price)
                        diff = (px - p.entry_price) if p.side == "BUY" else (p.entry_price - px)
                        upnl = diff * p.qty
                        col = "green" if upnl >= 0 else "red"
                        text += f"[b]{sym}[/b] {p.side} qty={p.qty:.6f} entry={p.entry_price:.6f} stop={p.stop_price:.6f} pnl=[color={col}]{upnl:.2f}[/color]\n"
                Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
                return

            if self.trade_mode == "SPOT":
                usdt = self._spot_balance("USDT")
                text = f"[b]SPOT[/b] USDT free={usdt:.2f}\n\n"
                # show base assets for allowlist
                for sym in self.allowlist:
                    if not sym.endswith("USDT"):
                        continue
                    base = sym.replace("USDT", "")
                    amt = self._spot_balance(base)
                    if amt > 0:
                        text += f"[b]{base}[/b] free={amt:.8f} (≈ {amt * self.current_prices.get(sym, 0.0):.2f} USDT)\n"
                Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
                return

            if self.trade_mode in ("MARGIN_CROSS", "MARGIN_ISOLATED"):
                if not self.margin:
                    return
                if self.trade_mode == "MARGIN_CROSS":
                    ml = self._margin_level_cross()
                    acc = self.margin.account()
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
                    text = f"[b]MARGIN_CROSS[/b] marginLevel={ml:.2f}\n\n"
                    for asset, free, borrowed, net in rows[:25]:
                        col = "green" if net >= 0 else "red"
                        text += f"[b]{asset}[/b] free={free:.6f} borrowed={borrowed:.6f} net=[color={col}]{net:.6f}[/color]\n"
                    Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
                else:
                    ml = self._margin_level_isolated_min()
                    csv = ",".join([s for s in self.allowlist if s.endswith("USDT")][:10])
                    data = self.margin.isolated_account(csv)
                    text = f"[b]MARGIN_ISOLATED[/b] minMarginLevel≈{ml:.2f}\n\n"
                    for a in (data.get("assets", []) or [])[:25]:
                        sym = a.get("symbol", "")
                        try:
                            ml2 = float(a.get("marginLevel", 0.0) or 0.0)
                        except Exception:
                            ml2 = 0.0
                        text += f"[b]{sym}[/b] marginLevel={ml2:.2f}\n"
                    Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
        except Exception as e:
            self.log_message(f"Positions: {e}", "error")

    # ─────────────────────────────────────────────────────────────
    # Close all
    # ─────────────────────────────────────────────────────────────
    def _confirm_close_all(self, *_):
        content = BoxLayout(orientation="vertical", spacing=10, padding=10)
        content.add_widget(Label(text="Fechar tudo (market) + cancelar ordens?", halign="center"))
        btns = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        yes = Button(text="✔ Confirmar", background_color=COLOR_RED)
        no = Button(text="✖ Cancelar", background_color=COLOR_GRAY)
        btns.add_widget(yes); btns.add_widget(no)
        content.add_widget(btns)
        popup = Popup(title="Fechar tudo", content=content, size_hint=(0.85, 0.44), auto_dismiss=False)
        yes.bind(on_press=lambda *_: (threading.Thread(target=self._close_all_positions, daemon=True).start(), popup.dismiss()))
        no.bind(on_press=lambda *_: popup.dismiss())
        popup.open()

    def _close_all_positions(self):
        try:
            if self.trade_mode == "PAPER":
                realized = 0.0
                for sym in list(self.paper_wallet.positions.keys()):
                    realized += self.paper_wallet.close_position(sym, self.current_prices.get(sym, 0.0) or 0.0)
                self.log_message(f"🧪 PAPER fechado. Realizado=${realized:.2f}")
                self._refresh_positions()
                return

            if self.trade_mode == "SPOT":
                if not self.spot:
                    return
                for sym in self.allowlist:
                    try:
                        self.spot.cancel_open_orders(sym)
                    except Exception:
                        pass
                    if not sym.endswith("USDT"):
                        continue
                    base = sym.replace("USDT","")
                    amt = self._spot_balance(base)
                    if amt <= 0:
                        continue
                    qty = self.symbols.round_qty(sym, amt)
                    if qty <= 0:
                        continue
                    try:
                        self.spot.new_order(symbol=sym, side="SELL", type="MARKET", quantity=str(qty))
                        self.log_message(f"🔒 SPOT close: SELL {qty} {sym}")
                    except Exception as e:
                        self.log_message(f"Close {sym}: {e}", "warning")
                self._refresh_positions()
                return

            if self.trade_mode in ("MARGIN_CROSS", "MARGIN_ISOLATED"):
                if not self.margin:
                    return
                iso = (self.trade_mode == "MARGIN_ISOLATED")
                for sym in self.allowlist:
                    try:
                        self.margin.cancel_all_open_orders(sym, is_isolated=iso)
                    except Exception:
                        pass
                # Best-effort: sell positive base balances for USDT and AUTO_REPAY
                acc = self.margin.account() if not iso else None
                if acc:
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
                            qty = self.symbols.round_qty(sym, net)
                            if qty <= 0:
                                continue
                            self.margin.order(symbol=sym, side="SELL", type="MARKET",
                                              quantity=str(qty),
                                              sideEffectType="AUTO_REPAY",
                                              isIsolated=("TRUE" if iso else "FALSE"))
                            self.log_message(f"🔒 MARGIN close: SELL {qty} {sym} (AUTO_REPAY)")
                self._refresh_positions()
        except Exception as e:
            self.log_message(f"Close all: {e}", "error")

    # ─────────────────────────────────────────────────────────────
    # Trading logic
    # ─────────────────────────────────────────────────────────────
    def _cooldown_ok(self, symbol: str) -> bool:
        last = float(self.cooldowns.get(symbol, 0.0) or 0.0)
        return (time.time() - last) >= COOLDOWN_SECONDS

    def _set_cooldown(self, symbol: str):
        self.cooldowns[symbol] = time.time()
        self._s("cooldowns", self.cooldowns)

    def predict_price(self, closes: np.ndarray) -> float:
        if not HAS_SKLEARN or self.model is None or len(closes) < 10:
            return float(closes[-1])
        try:
            X = np.arange(len(closes), dtype=float).reshape(-1, 1)
            y = np.log(closes.astype(float))
            self.model.fit(X, y)
            pred = float(np.exp(self.model.predict([[float(len(closes))]])[0]))
            return pred
        except Exception:
            return float(closes[-1])

    def decide_trade(self, symbol: str, df: pd.DataFrame, px: float) -> Tuple[Optional[str], float, float, str, float]:
        # returns (side, raw_qty, stop_dist, reason, expected_price)
        short = df["close"].ewm(span=int(self.ema_short_slider.value), adjust=False).mean().iloc[-1]
        long = df["close"].ewm(span=int(self.ema_long_slider.value), adjust=False).mean().iloc[-1]
        rsi = float(df["rsi"].iloc[-1]) if "rsi" in df else 50.0
        atr = float(df["atr"].iloc[-1]) if "atr" in df else 0.0
        pred = self.predict_price(df["close"].values.astype(float))

        total_usdt = self.balance if self.trade_mode == "PAPER" else max(self.balance, 0.0)
        risk_usd = total_usdt * (float(self.risk_pct_slider.value) / 100.0)
        if symbol == "PEPEUSDT":
            risk_usd *= PEPE_SIZE_MULT

        stop_dist = max(atr * ATR_STOP_MULT, px * 0.005)
        raw_qty = (risk_usd / stop_dist) if stop_dist > 0 else 0.0

        # SPOT: no short-selling. Allow SELL only if position exists.
        if self.trade_mode == "SPOT":
            if short > long and pred > px and rsi < 70:
                return "BUY", raw_qty, stop_dist, "SPOT LONG: EMA+Pred", pred
            return None, 0.0, 0.0, "No signal", pred

        # PAPER/MARGIN can "SELL" (margin supports short; paper simulates)
        if short > long and pred > px and rsi < 70:
            return "BUY", raw_qty, stop_dist, "LONG: EMA+Pred", pred
        if short < long and pred < px and rsi > 30:
            return "SELL", raw_qty, stop_dist, "SHORT: EMA+Pred", pred
        return None, 0.0, 0.0, "No signal", pred

    def _update_balance(self):
        try:
            if self.trade_mode == "PAPER":
                self.paper_wallet.mark_to_market(self.current_prices)
                self.pnl = self.paper_wallet.pnl_unreal
                self.balance = self.paper_wallet.balance_usdt
                return
            if self.trade_mode == "SPOT":
                self.balance = self._spot_balance("USDT")
                self.pnl = 0.0
                return
            if self.trade_mode == "MARGIN_CROSS":
                ml = self._margin_level_cross()
                self.balance = float(self.margin.account().get("totalNetAssetOfBtc", 0.0) or 0.0)  # BTC units (fallback)
                self.pnl = 0.0
                self.margin_conservative = (ml > 0 and ml < MARGIN_CONSERVATIVE)
                return
            if self.trade_mode == "MARGIN_ISOLATED":
                ml = self._margin_level_isolated_min()
                self.pnl = 0.0
                self.margin_conservative = (ml > 0 and ml < MARGIN_CONSERVATIVE)
                return
        except Exception:
            pass

    def execute_trade(self, symbol: str, side: str, raw_qty: float, entry_price: float, stop_dist: float):
        qty = self.symbols.round_qty(symbol, raw_qty)
        if qty <= 0:
            return
        stop_raw = (entry_price - stop_dist) if side == "BUY" else (entry_price + stop_dist)
        stop_px = self.symbols.round_price(symbol, stop_raw)

        if self.trade_mode == "PAPER":
            self.paper_wallet.open_position(PaperPosition(symbol, side, qty, entry_price, stop_px))
            self._set_cooldown(symbol)
            self.log_message(f"🧪 PAPER {side} {qty:.6f} {symbol} @ {entry_price:.6f} stop={stop_px:.6f}")
            return

        if self.trade_mode == "SPOT":
            if not self.spot:
                return
            # SPOT only LONG (BUY). SELL is used only for closing holdings.
            if side == "SELL":
                self.log_message("SPOT não suporta short. SELL apenas para fechar posição.", "warning")
                return
            try:
                # cancel old open orders (best-effort)
                try: self.spot.cancel_open_orders(symbol)
                except Exception: pass
                self.spot.new_order(symbol=symbol, side="BUY", type="MARKET", quantity=str(qty))
                self._set_cooldown(symbol)
                self.log_message(f"✅ SPOT BUY {qty} {symbol} (market)")

                # Stop-loss best-effort via OCO: takeProfit omitted; we use only stop leg if supported.
                # Some symbols require both price & stopLimitPrice; we set both near stop.
                stop_limit = self.symbols.round_price(symbol, stop_px * 0.999)
                try:
                    self.spot.new_oco(
                        symbol=symbol,
                        side="SELL",
                        quantity=str(qty),
                        price=str(self.symbols.round_price(symbol, entry_price * 1.02)),  # minimal TP leg
                        stopPrice=str(stop_px),
                        stopLimitPrice=str(stop_limit),
                        stopLimitTimeInForce="GTC",
                    )
                    self.log_message(f"   OCO criado: stop={stop_px:.6f} stopLimit={stop_limit:.6f}")
                except Exception as e:
                    self.log_message(f"⚠️ OCO/Stop falhou: {e}", "warning")
            except Exception as e:
                self.log_message(f"❌ SPOT order: {e}", "error")
            return

        if self.trade_mode in ("MARGIN_CROSS", "MARGIN_ISOLATED"):
            if not self.margin:
                return
            iso = (self.trade_mode == "MARGIN_ISOLATED")
            try:
                try:
                    self.margin.cancel_all_open_orders(symbol, is_isolated=iso)
                except Exception:
                    pass
                side_effect = "MARGIN_BUY" if side == "BUY" else "AUTO_REPAY"
                self.margin.order(
                    symbol=symbol,
                    side=side,
                    type="MARKET",
                    quantity=str(qty),
                    sideEffectType=side_effect,
                    isIsolated=("TRUE" if iso else "FALSE"),
                    newOrderRespType="RESULT",
                )
                self._set_cooldown(symbol)
                self.log_message(f"✅ {self.trade_mode} {side} {qty} {symbol} (market) sideEffect={side_effect}")

                # Stop loss best-effort via STOP_LOSS_LIMIT
                stop_side = "SELL" if side == "BUY" else "BUY"
                limit_px = self.symbols.round_price(symbol, stop_px * (0.999 if stop_side == "SELL" else 1.001))
                try:
                    self.margin.order(
                        symbol=symbol,
                        side=stop_side,
                        type="STOP_LOSS_LIMIT",
                        timeInForce="GTC",
                        quantity=str(qty),
                        price=str(limit_px),
                        stopPrice=str(stop_px),
                        sideEffectType="AUTO_REPAY",
                        isIsolated=("TRUE" if iso else "FALSE"),
                    )
                    self.log_message(f"   StopLossLimit: stop={stop_px:.6f} limit={limit_px:.6f} ({stop_side})")
                except Exception as e:
                    self.log_message(f"⚠️ StopLoss falhou: {e}", "warning")

            except Exception as e:
                self.log_message(f"❌ MARGIN order: {e}", "error")
            return

    # ─────────────────────────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────────────────────────
    def bot_loop(self):
        while not self._stop_event.is_set():
            try:
                # 1) prices
                prices = {}
                for sym in self.allowlist:
                    if not sym.endswith("USDT"):
                        continue
                    bt = self.public.book_ticker(sym)
                    mid = (float(bt["bidPrice"]) + float(bt["askPrice"])) / 2.0
                    prices[sym] = mid
                self.current_prices = prices

                # 2) paper stops
                if self.trade_mode == "PAPER":
                    hit = self.paper_wallet.check_stops(prices)
                    for sym in hit:
                        self.log_message(f"🧪 PAPER stop atingido: {sym}")

                # 3) update balances
                self._update_balance()

                # 4) margin safety gate
                if self.trade_mode in ("MARGIN_CROSS", "MARGIN_ISOLATED"):
                    ml = self._margin_level_cross() if self.trade_mode == "MARGIN_CROSS" else self._margin_level_isolated_min()
                    if ml > 0 and ml < MARGIN_CRITICAL:
                        self.log_message(f"🛑 MARGIN CRITICAL ml={ml:.2f} -> fechando tudo", "error")
                        self._close_all_positions()
                        self._stop_event.wait(10)
                        continue
                    if ml > 0 and ml < MARGIN_WARNING:
                        self.log_message(f"⚠️ MARGIN WARNING ml={ml:.2f} -> bloqueando novas entradas", "warning")
                        self.margin_conservative = True
                    elif ml > 0 and ml >= MARGIN_CONSERVATIVE:
                        self.margin_conservative = False

                # 5) trade decisions (one per cycle: pick best signal)
                best = None  # (score, sym, side, qty, stop_dist, reason)
                for sym, px in prices.items():
                    if not self._cooldown_ok(sym):
                        continue
                    # quick conservative gate for margin
                    if self.trade_mode in ("MARGIN_CROSS", "MARGIN_ISOLATED") and self.margin_conservative:
                        continue

                    kl = self.public.klines_5m_futures(sym, limit=160)
                    df = klines_to_df(kl)
                    side, raw_qty, stop_dist, reason, pred = self.decide_trade(sym, df, px)
                    if not side:
                        continue
                    # score by expected edge
                    edge = (pred - px) / px if px > 0 else 0.0
                    score = abs(edge)
                    if best is None or score > best[0]:
                        best = (score, sym, side, raw_qty, stop_dist, reason)

                if best:
                    _, sym, side, raw_qty, stop_dist, reason = best
                    self.last_signal = f"{sym} {reason}"
                    self.last_signal_color = COLOR_GREEN if side == "BUY" else COLOR_RED
                    self.log_message(f"📊 SINAL: {self.last_signal}")
                    self.execute_trade(sym, side, raw_qty, prices[sym], stop_dist)
                else:
                    self.last_signal = "—"
                    self.last_signal_color = COLOR_GRAY

                # 6) refresh positions (async)
                threading.Thread(target=self._refresh_positions, daemon=True).start()

                self._stop_event.wait(UPDATE_INTERVAL)

            except Exception as e:
                self.log_message(f"❌ Loop: {e}", "error")
                self._stop_event.wait(10)

    # ─────────────────────────────────────────────────────────────
    # UI tick
    # ─────────────────────────────────────────────────────────────
    def update_ui(self, _dt):
        # show avg price of first symbol (or BTC)
        px = self.current_prices.get("BTCUSDT") or next(iter(self.current_prices.values()), 0.0)
        self.price_label.text = f"💰 ${px:,.2f}" if px else "💰 --"
        self.pnl_label.text = f"PnL: ${self.pnl:,.2f}"
        self.pnl_label.color = COLOR_GREEN if self.pnl >= 0 else COLOR_RED
        self.balance_label.text = f"Saldo: ${self.balance:,.2f}" if self.balance else "Saldo: --"
        self.signal_label.text = self.last_signal
        self.signal_label.color = self.last_signal_color
        self.pnl_bar.value = max(0, min(200, 100 + self.pnl * 2))

# ─────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────
class WhaleHunterApp(App):
    def build(self):
        self.title = "Whale Hunter v2.4 🐋"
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
