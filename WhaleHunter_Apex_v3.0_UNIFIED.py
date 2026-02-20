"""
Whale Hunter Mobile App — Versão Kivy para iPad/Android
Autor: Adaptado para Francini
Versão: 2.2 (BINANCE 2026 UPDATE)

AMBIENTE
- REAL  → USDⓈ-M Futures TESTNET (via python-binance para ordens a mercado)
  REST base (testnet oficial): https://demo-fapi.binance.com
- PAPER → sem auth; candles via endpoint público https://fapi.binance.com

WEBSOCKET (DUAS FAMÍLIAS — IMPORTANTE)
1) Market Streams (DADOS)
   - mainnet: wss://fstream.binance.com
   - testnet: wss://fstream.binancefuture.com
2) WebSocket API (TRADE/ORDENS via WS)
   - mainnet: wss://ws-fapi.binance.com/ws-fapi/v1
   - testnet: wss://testnet.binancefuture.com/ws-fapi/v1

PATCHES v2.2 (síntese do que faltava)
[FIX 9]  STOP/TRAILING migrados para Algo Service (POST /fapi/v1/algoOrder).
[FIX 10] "Fechar tudo" cancela ordens normais + ALGO (DELETE /fapi/v1/algoOpenOrders).
[FIX 11] callbackRate (TRAILING) clamp 0.1–10.0 (USDⓈ-M).
[FIX 12] tickSize (PRICE_FILTER) + stepSize (LOT_SIZE) via exchangeInfo:
         _round_price() e _round_qty() corretos para QUALQUER símbolo.
[FIX 13] Sinais “derivatives-grade” (públicos): premiumIndex (mark/funding), openInterest,
         global long/short ratio (stub pronto).
[FIX 14] requests.Session com retry/backoff + keep-alive (mobile-friendly).
"""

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
from typing import Optional, List, Dict, Any

import pandas as pd
import numpy as np
import requests

# ── Binance ───────────────────────────────────────────────────────────

try:
    from binance.client import Client
    from binance.enums import (
        SIDE_BUY, SIDE_SELL,
        ORDER_TYPE_MARKET,
        ORDER_TYPE_STOP_MARKET,
        ORDER_TYPE_TRAILING_STOP_MARKET,
        KLINE_INTERVAL_5MINUTE,
    )
    HAS_BINANCE = True
except Exception:
    HAS_BINANCE = False
    SIDE_BUY = "BUY"
    SIDE_SELL = "SELL"
    ORDER_TYPE_MARKET = "MARKET"
    ORDER_TYPE_STOP_MARKET = "STOP_MARKET"
    ORDER_TYPE_TRAILING_STOP_MARKET = "TRAILING_STOP_MARKET"
    KLINE_INTERVAL_5MINUTE = "5m"

# ── TA-Lib ────────────────────────────────────────────────────────────

try:
    import talib
    HAS_TALIB = True
except Exception:
    HAS_TALIB = False

# ── scikit-learn ──────────────────────────────────────────────────────

try:
    from sklearn.linear_model import LinearRegression
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

# ── On-chain ──────────────────────────────────────────────────────────

try:
    from solana.rpc.api import Client as SolanaClient
    HAS_SOLANA = True
except Exception:
    HAS_SOLANA = False

try:
    from etherscan import Etherscan
    HAS_ETHERSCAN = True
except Exception:
    HAS_ETHERSCAN = False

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
from kivy.uix.spinner import Spinner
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

# ────────────────────────────────────────────────────────────────
# BINANCE BASE URLS (oficial)
# ────────────────────────────────────────────────────────────────

BINANCE_USDM_REST_MAINNET = "https://fapi.binance.com"
BINANCE_USDM_REST_TESTNET = "https://demo-fapi.binance.com"  # oficial (USDS-M futures testnet)

BINANCE_WS_STREAM_MAINNET = "wss://fstream.binance.com"
BINANCE_WS_STREAM_TESTNET = "wss://fstream.binancefuture.com"

BINANCE_WS_API_MAINNET = "wss://ws-fapi.binance.com/ws-fapi/v1"
BINANCE_WS_API_TESTNET = "wss://testnet.binancefuture.com/ws-fapi/v1"

# ─────────────────────────────────────────────────────────────────────
# ECONOPHYSICS: Hurst (stable R/S) + MF-DFA (fast) + Entropy + LLE proxy
# ─────────────────────────────────────────────────────────────────────

def hurst_rs_stable(prices_or_returns,
                    use_returns=True,
                    min_lag=8,
                    max_lag=64,
                    step=2,
                    min_windows=6):
    """
    Stabilized R/S Hurst estimator.
    Returns: (H, ok, diag)
    - Use log-returns by default.
    - Multiple windows per lag (stride ~ lag/2).
    - Trims extreme lags to reduce leverage on short samples.
    """
    x = np.asarray(prices_or_returns, dtype=float)
    if x.ndim != 1 or len(x) < 120:
        return 0.5, False, {"reason": "too_short"}

    if use_returns:
        x = np.diff(np.log(np.maximum(x, 1e-12)))
        if len(x) < 120:
            return 0.5, False, {"reason": "returns_too_short"}

    n = len(x)
    max_lag = int(min(max_lag, n // 3))
    if max_lag <= min_lag + 2:
        return 0.5, False, {"reason": "bad_lags"}

    lags = np.arange(min_lag, max_lag + 1, step, dtype=int)
    rs = []
    used_lags = []
    windows_used = []

    for lag in lags:
        stride = max(1, lag // 2)
        vals = []
        for s in range(0, n - lag + 1, stride):
            sub = x[s:s + lag]
            m_ = sub.mean()
            y = np.cumsum(sub - m_)
            R = float(y.max() - y.min())
            S = float(sub.std(ddof=1))
            if S > 0:
                vals.append(R / S)
        if len(vals) >= min_windows:
            rs.append(float(np.mean(vals)))
            used_lags.append(float(lag))
            windows_used.append(len(vals))

    if len(rs) < 8:
        return 0.5, False, {"reason": "insufficient_windows", "lags": int(len(rs))}

    used_lags = np.asarray(used_lags, dtype=float)
    rs = np.asarray(rs, dtype=float)

    k = len(rs)
    lo = int(np.floor(0.15 * k))
    hi = int(np.ceil(0.85 * k))
    used_lags_t = used_lags[lo:hi]
    rs_t = rs[lo:hi]
    if len(rs_t) < 6:
        return 0.5, False, {"reason": "trim_too_aggressive"}

    H = float(np.polyfit(np.log(used_lags_t), np.log(rs_t), 1)[0])
    H = float(np.clip(H, 0.0, 1.0))

    diag = {
        "n": int(n),
        "lags_used": int(len(rs)),
        "avg_windows_per_lag": float(np.mean(windows_used)) if windows_used else 0.0,
        "lags_range": (float(used_lags.min()), float(used_lags.max())),
    }
    return H, True, diag


def shannon_entropy(x, bins=48):
    """Histogram-based Shannon entropy (nats). Higher = more random/noisy."""
    x = np.asarray(x, dtype=float)
    if len(x) < 50:
        return float("nan")
    hist, _ = np.histogram(x, bins=bins, density=True)
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def lle_proxy(returns, window=60):
    """
    A lightweight chaos/instability proxy (NOT a real Lyapunov exponent).
    Uses mean(|Δr|) / std(r) ratio; higher = more unstable.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) < window + 2:
        return float("nan")
    seg = r[-window:]
    dr = np.diff(seg)
    denom = float(np.std(seg) + 1e-12)
    return float(np.mean(np.abs(dr)) / denom)


def hill_tail_alpha(abs_returns, k_frac=0.1):
    """
    Hill estimator for tail index alpha on |returns|.
    Smaller alpha => fatter tails.
    """
    x = np.asarray(abs_returns, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x > 0]
    n = len(x)
    if n < 120:
        return float("nan")
    x = np.sort(x)
    k = int(max(10, min(n - 1, round(n * k_frac))))
    x_tail = x[-k:]
    x_min = x_tail[0]
    if x_min <= 0:
        return float("nan")
    return float(1.0 / (np.mean(np.log(x_tail / x_min)) + 1e-12))


def mfdfa_fast(returns,
               scales=(16, 24, 32, 48, 64, 96, 128),
               q_range=(-4, -2, 0, 2, 4),
               order=1):
    """
    Fast MF-DFA (NumPy-only). Returns dict with Hq, alpha, f_alpha, delta_alpha.
    Uses a small q grid and scale set to keep mobile-friendly.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < max(scales) * 2:
        return {"ok": False, "reason": "too_short"}

    y = np.cumsum(r - np.mean(r))
    q_range = np.asarray(q_range, dtype=float)
    scales = np.asarray(scales, dtype=int)

    Fq = np.zeros((len(q_range), len(scales)), dtype=float)

    for s_idx, s in enumerate(scales):
        num_seg = int(len(y) // s)
        if num_seg < 2:
            continue
        rms = []
        # forward and backward segments for robustness
        for v in range(2 * num_seg):
            if v < num_seg:
                start = v * s
            else:
                start = len(y) - (v - num_seg + 1) * s
            end = start + s
            if start < 0 or end > len(y):
                continue
            seg = y[start:end]
            x_seg = np.arange(s, dtype=float)
            coeffs = np.polyfit(x_seg, seg, order)
            trend = np.polyval(coeffs, x_seg)
            detr = seg - trend
            rms.append(np.sqrt(np.mean(detr * detr)))
        rms = np.asarray(rms, dtype=float)
        rms = rms[rms > 0]
        if len(rms) < 4:
            continue

        for q_idx, q in enumerate(q_range):
            if q == 0:
                Fq[q_idx, s_idx] = np.exp(np.mean(np.log(rms * rms + 1e-24)) / 2.0)
            else:
                Fq[q_idx, s_idx] = float(np.mean(rms ** q) ** (1.0 / q))

    Hq = np.full(len(q_range), np.nan, dtype=float)
    log_s = np.log(scales.astype(float))
    for q_idx in range(len(q_range)):
        fq = Fq[q_idx]
        mask = np.isfinite(fq) & (fq > 0)
        if mask.sum() < 3:
            continue
        Hq[q_idx] = float(np.polyfit(log_s[mask], np.log(fq[mask]), 1)[0])

    if not np.isfinite(Hq).all():
        return {"ok": False, "reason": "nan_hq"}

    tau_q = q_range * Hq - 1.0
    alpha = np.gradient(tau_q) / np.gradient(q_range)
    f_alpha = q_range * alpha - tau_q
    delta_alpha = float(np.nanmax(alpha) - np.nanmin(alpha))

    return {
        "ok": True,
        "q": q_range,
        "Hq": Hq,
        "alpha": alpha,
        "f_alpha": f_alpha,
        "delta_alpha": delta_alpha,
    }


class EconoAnalyzer:
    """
    Small, fast regime classifier for nonstationary financial series.
    Outputs:
      - hurst (stable R/S on log-returns)
      - entropy (returns histogram entropy)
      - lle (proxy)
      - tail_alpha (Hill on |returns|)
      - mfdfa_delta_alpha (optional; uses mfdfa_fast)
      - risk_mult, stop_mult (simple heuristics)
    """
    def __init__(self,
                 hurst_thr=0.55,
                 entropy_max=3.6,
                 lle_max=0.18,
                 mfdfa_max_delta_alpha=0.50,
                 use_mfdfa=True):
        self.hurst_thr = float(hurst_thr)
        self.entropy_max = float(entropy_max)
        self.lle_max = float(lle_max)
        self.mfdfa_max_delta_alpha = float(mfdfa_max_delta_alpha)
        self.use_mfdfa = bool(use_mfdfa)

    def analyze(self, closes):
        c = np.asarray(closes, dtype=float)
        c = c[np.isfinite(c)]
        if len(c) < 200:
            return {"ok": False, "reason": "too_short"}

        r = np.diff(np.log(np.maximum(c, 1e-12)))
        if len(r) < 200:
            return {"ok": False, "reason": "returns_too_short"}

        H, okH, _ = hurst_rs_stable(c, use_returns=True)
        ent = shannon_entropy(r, bins=48)
        lle = lle_proxy(r, window=60)
        alpha = hill_tail_alpha(np.abs(r), k_frac=0.1)

        mf = {"ok": False}
        if self.use_mfdfa:
            mf = mfdfa_fast(r[-512:] if len(r) > 512 else r)
        d_alpha = float(mf.get("delta_alpha", float("nan"))) if mf else float("nan")

        # Heuristics:
        # - Fat tails (alpha small) => reduce risk, widen stop
        # - Higher chaos/multifractality => reduce risk
        risk_mult = 1.0
        stop_mult = 1.0

        if np.isfinite(alpha):
            # alpha≈2 is "Gaussian-ish"; alpha<1.5 is nasty
            risk_mult *= float(np.clip(alpha / 2.0, 0.45, 1.0))
            stop_mult *= float(np.clip(2.0 / max(alpha, 0.8), 1.0, 2.5))

        if np.isfinite(ent):
            # high entropy => noisy => smaller size
            risk_mult *= float(np.clip((self.entropy_max / max(ent, 1e-6)), 0.5, 1.0))

        if np.isfinite(d_alpha):
            # wide spectrum => complex => smaller size
            risk_mult *= float(np.clip((self.mfdfa_max_delta_alpha / max(d_alpha, 1e-6)), 0.45, 1.0))

        ok = True
        reasons = []
        if okH and H < self.hurst_thr:
            ok = False
            reasons.append("hurst_low")
        if np.isfinite(ent) and ent > self.entropy_max:
            ok = False
            reasons.append("entropy_high")
        if np.isfinite(lle) and lle > self.lle_max:
            ok = False
            reasons.append("lle_high")
        if self.use_mfdfa and mf.get("ok") and np.isfinite(d_alpha) and d_alpha > self.mfdfa_max_delta_alpha:
            ok = False
            reasons.append("mfdfa_wide")

        return {
            "ok": bool(ok),
            "reasons": reasons,
            "hurst": float(H),
            "hurst_ok": bool(okH),
            "entropy": float(ent) if np.isfinite(ent) else float("nan"),
            "lle": float(lle) if np.isfinite(lle) else float("nan"),
            "tail_alpha": float(alpha) if np.isfinite(alpha) else float("nan"),
            "mfdfa_delta_alpha": float(d_alpha) if np.isfinite(d_alpha) else float("nan"),
            "risk_mult": float(np.clip(risk_mult, 0.2, 1.0)),
            "stop_mult": float(np.clip(stop_mult, 1.0, 3.0)),
        }

# ────────────────────────────────────────────────────────────────
# HTTP SESSION (retry/backoff + keep-alive)
# ────────────────────────────────────────────────────────────────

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
            total=4,
            connect=4,
            read=4,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST", "PUT", "DELETE"),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
    return s


# ────────────────────────────────────────────────────────────────
# BINANCE ALGO SERVICE (ASSINADO) — P0 após 2025-12-09
# ────────────────────────────────────────────────────────────────

class BinanceAlgoREST:
    """
    Cliente mínimo (assinado) para os endpoints do Algo Service (USDS-M futures):
    - POST   /fapi/v1/algoOrder
    - DELETE /fapi/v1/algoOpenOrders
    - GET    /fapi/v1/openAlgoOrders
    """
    def __init__(self, api_key: str, api_secret: str, testnet: bool = True):
        self.api_key = (api_key or "").strip()
        self.api_secret = (api_secret or "").strip()
        self.base = BINANCE_USDM_REST_TESTNET if testnet else BINANCE_USDM_REST_MAINNET
        self.s = build_session()
        self._time_offset_ms = 0
        self._last_time_sync = 0.0

    def _sync_time(self) -> None:
        if time.time() - self._last_time_sync < 300:
            return
        try:
            r = self.s.get(f"{self.base}/fapi/v1/time", timeout=5)
            r.raise_for_status()
            server = int(r.json()["serverTime"])
            local = int(time.time() * 1000)
            self._time_offset_ms = server - local
            self._last_time_sync = time.time()
        except Exception:
            pass

    def _signed_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self._sync_time()
        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000) + int(self._time_offset_ms)
        qs = urlencode(p, doseq=True)
        sig = hmac.new(
            self.api_secret.encode("utf-8"),
            qs.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        p["signature"] = sig
        return p

    def _req(self, method: str, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Chaves Binance ausentes (AlgoService).")
        headers = {"X-MBX-APIKEY": self.api_key}
        url = f"{self.base}{path}"
        p = self._signed_params(params)

        r = self.s.request(method, url, params=p, headers=headers, timeout=10)

        # tenta json sempre
        try:
            data = r.json()
        except Exception:
            r.raise_for_status()
            return {}

        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} | {data}")
        return data

    def new_algo_order(self, **params) -> Dict[str, Any]:
        return self._req("POST", "/fapi/v1/algoOrder", params)

    def cancel_all_algo_open_orders(self, symbol: str) -> Dict[str, Any]:
        return self._req("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})

    def open_algo_orders(self, symbol: str) -> Dict[str, Any]:
        return self._req("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol})


# ────────────────────────────────────────────────────────────────
# ANALYTICS FUTURES (público) — premiumIndex, OI, long/short
# ────────────────────────────────────────────────────────────────

class FuturesAnalytics:
    def __init__(self, use_mainnet: bool = True):
        self.base = BINANCE_USDM_REST_MAINNET if use_mainnet else BINANCE_USDM_REST_TESTNET
        self.s = build_session()

    def premium_index(self, symbol: str) -> Optional[Dict[str, Any]]:
        try:
            r = self.s.get(f"{self.base}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=7)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def open_interest(self, symbol: str) -> Optional[Dict[str, Any]]:
        try:
            r = self.s.get(f"{self.base}/fapi/v1/openInterest", params={"symbol": symbol}, timeout=7)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def global_long_short_ratio(self, symbol: str, period: str = "5m") -> Optional[Dict[str, Any]]:
        try:
            r = self.s.get(
                "https://fapi.binance.com/futures/data/globalLongShortAccountRatio",
                params={"symbol": symbol, "period": period, "limit": 1},
                timeout=7,
            )
            r.raise_for_status()
            arr = r.json()
            return arr[0] if isinstance(arr, list) and arr else None
        except Exception:
            return None


# ────────────────────────────────────────────────────────────────
# LOGGING
# ────────────────────────────────────────────────────────────────

LOG_FILE = "whale_hunter.log"
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
app_logger = logging.getLogger("WhaleHunter")
app_logger.setLevel(logging.DEBUG)
if not any(isinstance(h, logging.FileHandler) for h in app_logger.handlers):
    app_logger.addHandler(_fh)
app_logger.addHandler(logging.StreamHandler())

# ────────────────────────────────────────────────────────────────
# CONSTANTES
# ────────────────────────────────────────────────────────────────

DEFAULT_SYMBOL = "PEPEUSDT"
DEFAULT_LEVERAGE = 20
UPDATE_INTERVAL = 300
MIN_BALANCE_USDT = 10.0
MAX_DRAWDOWN_PCT = 0.10
COOLDOWN_SECONDS = 60
MAX_LOG_LINES = 200
WHALE_USD_THRESHOLD = 100_000
PEPE_ETH_CONTRACT = "0x6982508145454ce325ddbe47a25d4ec3d2311933"

BINANCE_TRAIL_MIN = 0.1
BINANCE_TRAIL_MAX = 10.0  # FIX 11 — USDⓈ-M min 0.1 max 10
ATR_STOP_MULT = 2.0
PAPER_WALLET_START = 1_000.0

COLOR_GREEN = (0.18, 0.80, 0.44, 1)
COLOR_RED = (0.90, 0.20, 0.20, 1)
COLOR_YELLOW = (1.00, 0.85, 0.20, 1)
COLOR_BLUE = (0.20, 0.60, 1.00, 1)
COLOR_WHITE = (1.00, 1.00, 1.00, 1)
COLOR_GRAY = (0.60, 0.60, 0.60, 1)

# ────────────────────────────────────────────────────────────────
# CARTEIRA VIRTUAL (PAPER)
# ────────────────────────────────────────────────────────────────

@dataclass
class PaperPosition:
    symbol: str
    side: str    # SIDE_BUY / SIDE_SELL
    qty: float
    entry_price: float
    stop_price: float
    trail_pct: float


@dataclass
class PaperWallet:
    balance: float = PAPER_WALLET_START
    positions: List[PaperPosition] = field(default_factory=list)
    pnl: float = 0.0  # PnL não realizado total

    def open_position(self, pos: PaperPosition) -> None:
        self.positions.append(pos)

    def mark_to_market(self, price: float) -> None:
        total = 0.0
        for p in self.positions:
            diff = (price - p.entry_price) if p.side == SIDE_BUY else (p.entry_price - price)
            total += diff * p.qty
        self.pnl = total

    def check_stops(self, price: float) -> List[PaperPosition]:
        """Remove posições cujo stop foi atingido; realiza P&L."""
        closed, remaining = [], []
        for p in self.positions:
            hit = (price <= p.stop_price) if p.side == SIDE_BUY else (price >= p.stop_price)
            if hit:
                diff = (price - p.entry_price) if p.side == SIDE_BUY else (p.entry_price - price)
                self.balance += diff * p.qty
                closed.append(p)
            else:
                remaining.append(p)
        self.positions = remaining
        return closed

    def close_all(self, price: float) -> float:
        realized = sum(
            ((price - p.entry_price) if p.side == SIDE_BUY else (p.entry_price - price)) * p.qty
            for p in self.positions
        )
        self.balance += realized
        self.pnl = 0.0
        self.positions = []
        return realized


# ────────────────────────────────────────────────────────────────
# WIDGET PRINCIPAL
# ────────────────────────────────────────────────────────────────

class WhaleHunterMobile(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", **kwargs)

        self.store = JsonStore("whale_hunter_config.json")
        self.http = build_session()

        # Estado
        self.running = False
        self.bot_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.paper_trade = True
        self.last_trade_time = 0.0
        self.initial_balance = 0.0
        self.peak_balance = 0.0

        # Dados em tempo real
        self.current_price = 0.0
        self.current_rsi = 0.0
        self.current_volume = 0.0
        self.pnl = 0.0
        self.balance = 0.0
        self.order_book_text = "Aguardando dados..."
        self.log_lines = deque(maxlen=MAX_LOG_LINES)
        self.open_positions = []
        self.last_signal = "—"
        self.last_signal_color = COLOR_WHITE

        # Clientes
        self.client: Optional[object] = None
        self.solana_client: Optional[object] = None
        self.eth_client: Optional[object] = None
        self.model = LinearRegression() if HAS_SKLEARN else None

        # Carteira paper
        self.paper_wallet = PaperWallet()

        # Cache de filtros por símbolo (stepSize + tickSize)
        self._filters_cache: Dict[str, Dict[str, Any]] = {}

        # Algo Service (condicionais)
        self.algo: Optional[BinanceAlgoREST] = None

        # Analytics derivatives-grade
        self.analytics = FuturesAnalytics(use_mainnet=True)

        self._load_all_config()
        self.econo_analyzer = EconoAnalyzer(
            hurst_thr=self.hurst_thr,
            entropy_max=self.entropy_max,
            lle_max=self.lle_max,
            mfdfa_max_delta_alpha=self.mfdfa_max_delta_alpha,
            use_mfdfa=self.use_mfdfa,
        )
        self.setup_ui()
        self._apply_ui_config()

        Clock.schedule_interval(self.update_ui, 1.0)
        app_logger.info("WhaleHunterMobile v2.2 inicializado.")

    # ═════════════════════════════════════════════════════════════════
    # PERSISTÊNCIA
    # ═════════════════════════════════════════════════════════════════

    def _g(self, key, default):
        try:
            return self.store.get(key)["value"]
        except Exception:
            return default

    def _s(self, key, value):
        self.store.put(key, value=value)

    def _load_all_config(self):
        self.binance_key = self._g("binance_key", "")
        self.binance_secret = self._g("binance_secret", "")
        self.etherscan_key = self._g("etherscan_key", "")
        self.solana_rpc = self._g("solana_rpc", "https://api.mainnet-beta.solana.com")
        self.cryptopanic_key = self._g("cryptopanic_key", "")
        self.paper_trade = bool(self._g("paper_trade", True))

        self.bot_mode = self._g("bot_mode", "FUTURES")
        self.econo_enabled = bool(self._g("econo_enabled", True))
        self.hurst_thr = float(self._g("hurst_thr", 0.55))
        self.entropy_max = float(self._g("entropy_max", 3.6))
        self.lle_max = float(self._g("lle_max", 0.18))
        self.mfdfa_max_delta_alpha = float(self._g("mfdfa_max_delta_alpha", 0.50))
        self.use_mfdfa = bool(self._g("use_mfdfa", True))
    def save_all_config(self):
        self._s("binance_key", self.binance_key)
        self._s("binance_secret", self.binance_secret)
        self._s("etherscan_key", self.etherscan_key)
        self._s("solana_rpc", self.solana_rpc)
        self._s("cryptopanic_key", self.cryptopanic_key)
        self._s("paper_trade", self.paper_trade)
        self._s("symbol", self.symbol_input.text.upper())
        self._s("leverage", int(self.leverage_slider.value))
        self._s("rsi_overbought", float(self.rsi_ob_slider.value))
        self._s("rsi_oversold", float(self.rsi_os_slider.value))
        self._s("ema_short", int(self.ema_short_slider.value))
        self._s("ema_long", int(self.ema_long_slider.value))
        self._s("risk_pct", float(self.risk_pct_slider.value))
        self._s("trailing_pct", float(self.trailing_pct_slider.value))
        self._s("operate_24h", self.operate_24h_switch.active)
        self._s("start_hour", int(self.start_hour_spinner.text))
        self._s("end_hour", int(self.end_hour_spinner.text))

        self._s("bot_mode", getattr(self, "bot_mode", "FUTURES"))
        self._s("econo_enabled", bool(getattr(self, "econo_enabled", True)))
        self._s("hurst_thr", float(getattr(self, "hurst_thr", 0.55)))
        self._s("entropy_max", float(getattr(self, "entropy_max", 3.6)))
        self._s("lle_max", float(getattr(self, "lle_max", 0.18)))
        self._s("mfdfa_max_delta_alpha", float(getattr(self, "mfdfa_max_delta_alpha", 0.50)))
        self._s("use_mfdfa", bool(getattr(self, "use_mfdfa", True)))
    def _apply_ui_config(self):
        self.symbol_input.text = str(self._g("symbol", DEFAULT_SYMBOL))
        self.leverage_slider.value = int(self._g("leverage", DEFAULT_LEVERAGE))
        self.rsi_ob_slider.value = float(self._g("rsi_overbought", 70))
        self.rsi_os_slider.value = float(self._g("rsi_oversold", 30))
        self.ema_short_slider.value = int(self._g("ema_short", 12))
        self.ema_long_slider.value = int(self._g("ema_long", 26))
        self.risk_pct_slider.value = float(self._g("risk_pct", 1.0))
        self.trailing_pct_slider.value = float(self._g("trailing_pct", 1.0))
        self.operate_24h_switch.active = bool(self._g("operate_24h", True))
        sh = str(self._g("start_hour", 0))
        eh = str(self._g("end_hour", 23))
        if sh in self.start_hour_spinner.values:
            self.start_hour_spinner.text = sh
        if eh in self.end_hour_spinner.values:
            self.end_hour_spinner.text = eh
        self.paper_switch.active = self.paper_trade
        if hasattr(self, "bot_spinner"):
            self.bot_spinner.text = str(getattr(self, "bot_mode", "FUTURES"))
        if hasattr(self, "econo_switch"):
            self.econo_switch.active = bool(getattr(self, "econo_enabled", True))
        # keep analyzer thresholds in sync
        if hasattr(self, "econo_analyzer"):
            self.econo_analyzer.hurst_thr = float(getattr(self, "hurst_thr", 0.55))
            self.econo_analyzer.entropy_max = float(getattr(self, "entropy_max", 3.6))
            self.econo_analyzer.lle_max = float(getattr(self, "lle_max", 0.18))
            self.econo_analyzer.mfdfa_max_delta_alpha = float(getattr(self, "mfdfa_max_delta_alpha", 0.50))
            self.econo_analyzer.use_mfdfa = bool(getattr(self, "use_mfdfa", True))

        self._refresh_mode_label()

    # ═════════════════════════════════════════════════════════════════
    # INTERFACE
    # ═════════════════════════════════════════════════════════════════

    def setup_ui(self):
        header = BoxLayout(size_hint=(1, 0.08), padding=[10, 4])
        header.add_widget(Label(text="🐋 WHALE HUNTER v2.2", font_size="18sp", bold=True, size_hint=(0.5, 1)))
        self.status_label = Label(text="🔴 OFF", font_size="15sp", color=COLOR_RED, size_hint=(0.2, 1))
        self.net_label = Label(text="TESTNET", font_size="12sp", color=COLOR_YELLOW, size_hint=(0.15, 1))
        self.mode_label = Label(text="PAPER", font_size="12sp", color=COLOR_YELLOW, size_hint=(0.15, 1))
        header.add_widget(self.status_label)
        header.add_widget(self.net_label)
        header.add_widget(self.mode_label)
        self.add_widget(header)

        self.tabs = TabbedPanel(do_default_tab=False, size_hint=(1, 0.92))
        self._build_tab_dashboard()
        self._build_tab_positions()
        self._build_tab_strategy()
        self._build_tab_news()
        self._build_tab_orderbook()
        self._build_tab_logs()
        self.add_widget(self.tabs)

    def _build_tab_dashboard(self):
        tab = TabbedPanelItem(text="📊 Dash")
        layout = BoxLayout(orientation="vertical", padding=8, spacing=6)

        cards = GridLayout(cols=2, size_hint=(1, 0.28), spacing=4)
        self.price_label = Label(text="Preço: --", font_size="15sp", bold=True)
        self.rsi_label = Label(text="RSI: --", font_size="15sp")
        self.volume_label = Label(text="Vol: --", font_size="15sp")
        self.pnl_label = Label(text="PnL: --", font_size="15sp")
        self.balance_label = Label(text="Saldo: --", font_size="15sp")
        self.signal_label = Label(text="Sinal: —", font_size="15sp")
        for w in (self.price_label, self.rsi_label, self.volume_label, self.pnl_label, self.balance_label, self.signal_label):
            cards.add_widget(w)
        layout.add_widget(cards)

        self.pnl_bar = ProgressBar(max=200, value=100, size_hint=(1, 0.03))
        layout.add_widget(self.pnl_bar)

        row1 = BoxLayout(size_hint=(1, 0.09))
        row1.add_widget(Label(text="Par:", size_hint=(0.18, 1)))
        self.symbol_input = TextInput(text=DEFAULT_SYMBOL, multiline=False, size_hint=(0.32, 1), font_size="15sp")
        row1.add_widget(self.symbol_input)
        row1.add_widget(Label(text="Alavancagem:", size_hint=(0.28, 1)))
        self.leverage_lbl = Label(text=f"{DEFAULT_LEVERAGE}x", size_hint=(0.22, 1))
        row1.add_widget(self.leverage_lbl)
        layout.add_widget(row1)

        self.leverage_slider = Slider(min=1, max=50, value=DEFAULT_LEVERAGE, size_hint=(1, 0.05))
        self.leverage_slider.bind(value=lambda i, v: setattr(self.leverage_lbl, "text", f"{int(v)}x"))
        layout.add_widget(self.leverage_slider)

        paper_row = BoxLayout(size_hint=(1, 0.09), spacing=6)
        paper_row.add_widget(Label(text="🧪 Paper Trade:", size_hint=(0.55, 1)))
        self.paper_switch = Switch(active=True, size_hint=(0.45, 1))
        self.paper_switch.bind(active=self._on_paper_toggle)
        paper_row.add_widget(self.paper_switch)
        layout.add_widget(paper_row)

        # ── Bot mode + Econophysics gate ───────────────────────────────
        mode_row = BoxLayout(size_hint=(1, 0.09), spacing=6)
        mode_row.add_widget(Label(text="Bot:", size_hint=(0.22, 1)))
        self.bot_spinner = Spinner(
            text=str(getattr(self, "bot_mode", "FUTURES")),
            values=["FUTURES", "CROSS_MARGIN", "CROSS_HEDGE"],
            size_hint=(0.78, 1)
        )
        self.bot_spinner.bind(text=self._on_bot_mode_change)
        mode_row.add_widget(self.bot_spinner)
        layout.add_widget(mode_row)

        econo_row = BoxLayout(size_hint=(1, 0.09), spacing=6)
        econo_row.add_widget(Label(text="Econo Gate:", size_hint=(0.55, 1)))
        self.econo_switch = Switch(active=bool(getattr(self, "econo_enabled", True)), size_hint=(0.45, 1))
        self.econo_switch.bind(active=self._on_econo_toggle)
        econo_row.add_widget(self.econo_switch)
        layout.add_widget(econo_row)

        self.econo_lbl = Label(text="Econo: —", size_hint=(1, 0.08))
        layout.add_widget(self.econo_lbl)

        ctrl = BoxLayout(size_hint=(1, 0.11), spacing=6)
        self.start_btn = Button(text="▶ INICIAR", background_color=COLOR_GREEN, font_size="16sp")
        self.start_btn.bind(on_press=self.toggle_bot)
        self.stop_btn = Button(text="⏹ PARAR", background_color=COLOR_RED, font_size="16sp")
        self.stop_btn.bind(on_press=self.stop_bot)
        ctrl.add_widget(self.start_btn)
        ctrl.add_widget(self.stop_btn)
        layout.add_widget(ctrl)

        api_btn = Button(text="🔑 Configurar Chaves de API", size_hint=(1, 0.08), background_color=COLOR_BLUE)
        api_btn.bind(on_press=self.open_config_popup)
        layout.add_widget(api_btn)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _on_paper_toggle(self, instance, value):
        self.paper_trade = value
        self._disconnect_client()
        self._refresh_mode_label()
        label = "PAPER (sem ordens reais)" if value else "REAL — Binance TESTNET"
        self.log_message(f"Modo alterado para: {label}")

    def _disconnect_client(self):
        self.client = None
        self.algo = None
        self._filters_cache.clear()

    def _refresh_mode_label(self):
        if self.paper_trade:
            self.mode_label.text = "PAPER"
            self.mode_label.color = COLOR_YELLOW
        else:
            self.mode_label.text = "REAL"
            self.mode_label.color = COLOR_RED
        self.net_label.text = f"TESTNET | {getattr(self, 'bot_mode', 'FUTURES')}"
        self.net_label.color = COLOR_YELLOW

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
        close_all = Button(text="❌ Fechar Todas", background_color=COLOR_RED)
        close_all.bind(on_press=self._confirm_close_all)
        btn_row.add_widget(ref)
        btn_row.add_widget(close_all)
        layout.add_widget(btn_row)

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
            row.add_widget(sl)
            row.add_widget(val)
            setattr(self, attr, sl)
            layout.add_widget(row)

        layout.add_widget(Label(text="[b]Indicadores[/b]", markup=True, size_hint_y=None, height=26, font_size="13sp"))
        add_row("RSI Sobrecomprado", "rsi_ob_slider", 50, 95, 70)
        add_row("RSI Sobrevendido", "rsi_os_slider", 5, 50, 30)
        add_row("EMA Curta (span)", "ema_short_slider", 3, 50, 12)
        add_row("EMA Longa (span)", "ema_long_slider", 10, 200, 26)

        layout.add_widget(Label(text="[b]Gestão de Risco[/b]", markup=True, size_hint_y=None, height=26, font_size="13sp"))
        add_row("Risco por Trade (%)", "risk_pct_slider", 0.1, 5.0, 1.0, step=0.1, fmt="{:.1f}%")
        add_row("Trailing Stop % [0.1–10]", "trailing_pct_slider", BINANCE_TRAIL_MIN, BINANCE_TRAIL_MAX, 1.0, step=0.1, fmt="{:.1f}%")

        layout.add_widget(Label(text="[b]Horário de Operação[/b]", markup=True, size_hint_y=None, height=26, font_size="13sp"))
        op24 = BoxLayout(size_hint_y=None, height=52)
        op24.add_widget(Label(text="Operar 24h:", size_hint=(0.6, 1)))
        self.operate_24h_switch = Switch(active=True, size_hint=(0.4, 1))
        op24.add_widget(self.operate_24h_switch)
        layout.add_widget(op24)

        hours = [str(h) for h in range(24)]
        hr = BoxLayout(size_hint_y=None, height=52)
        hr.add_widget(Label(text="Início:", size_hint=(0.2, 1)))
        self.start_hour_spinner = Spinner(values=hours, text="0", size_hint=(0.3, 1))
        hr.add_widget(self.start_hour_spinner)
        hr.add_widget(Label(text="Fim:", size_hint=(0.2, 1)))
        self.end_hour_spinner = Spinner(values=hours, text="23", size_hint=(0.3, 1))
        hr.add_widget(self.end_hour_spinner)
        layout.add_widget(hr)

        save = Button(text="💾 Salvar Estratégia", size_hint_y=None, height=50, background_color=COLOR_GREEN)
        save.bind(on_press=lambda x: (self.save_all_config(), self.log_message("✅ Estratégia salva.")))
        layout.add_widget(save)

        scroll.add_widget(layout)
        tab.add_widget(scroll)
        self.tabs.add_widget(tab)

    def _build_tab_news(self):
        tab = TabbedPanelItem(text="📰 News")
        layout = BoxLayout(orientation="vertical")
        scroll = ScrollView(size_hint=(1, 0.88))
        self.news_label = Label(
            text='Toque em "Atualizar" para carregar notícias.',
            size_hint_y=None,
            markup=True,
            text_size=(Window.width - 20, None),
            halign="left",
            valign="top",
            font_size="13sp",
        )
        self.news_label.bind(texture_size=self.news_label.setter("size"))
        scroll.add_widget(self.news_label)
        layout.add_widget(scroll)
        btns = BoxLayout(size_hint=(1, 0.08), spacing=4)
        r = Button(text="🔄 Atualizar")
        r.bind(on_press=self.fetch_news)
        w = Button(text="🐳 Whales")
        w.bind(on_press=self.check_whales)
        btns.add_widget(r)
        btns.add_widget(w)
        layout.add_widget(btns)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_orderbook(self):
        tab = TabbedPanelItem(text="📈 Book")
        layout = BoxLayout(orientation="vertical")
        scroll = ScrollView()
        self.book_label = Label(
            text="Aguardando dados...",
            size_hint_y=None,
            markup=True,
            text_size=(Window.width - 20, None),
            halign="left",
            valign="top",
            font_size="13sp",
        )
        self.book_label.bind(texture_size=self.book_label.setter("size"))
        scroll.add_widget(self.book_label)
        layout.add_widget(scroll)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _build_tab_logs(self):
        tab = TabbedPanelItem(text="📝 Logs")
        layout = BoxLayout(orientation="vertical")
        scroll = ScrollView(size_hint=(1, 0.9))
        self.log_label = Label(
            text="",
            size_hint_y=None,
            markup=True,
            text_size=(Window.width - 20, None),
            halign="left",
            valign="top",
            font_size="12sp",
        )
        self.log_label.bind(texture_size=self.log_label.setter("size"))
        scroll.add_widget(self.log_label)
        layout.add_widget(scroll)
        btns = BoxLayout(size_hint=(1, 0.08), spacing=4)
        cl = Button(text="🗑 Limpar")
        cl.bind(on_press=lambda x: self.clear_logs())
        lf = Button(text="📄 Caminho do Log")
        lf.bind(on_press=lambda x: self.log_message(f"Log: {os.path.abspath(LOG_FILE)}"))
        btns.add_widget(cl)
        btns.add_widget(lf)
        layout.add_widget(btns)
        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    # ═════════════════════════════════════════════════════════════════
    # POPUP CHAVES
    # ═════════════════════════════════════════════════════════════════

    def open_config_popup(self, instance=None):
        content = BoxLayout(orientation="vertical", spacing=8, padding=10)
        fields = [
            ("Binance API Key:", "binance_key", False),
            ("Binance Secret:", "binance_secret", True),
            ("Etherscan Key:", "etherscan_key", False),
            ("Solana RPC URL:", "solana_rpc", False),
            ("CryptoPanic Key:", "cryptopanic_key", False),
        ]
        inputs = {}
        for lbl, attr, pwd in fields:
            content.add_widget(Label(text=lbl, size_hint=(1, None), height=26))
            ti = TextInput(text=getattr(self, attr, ""), multiline=False, password=pwd, size_hint=(1, None), height=38)
            content.add_widget(ti)
            inputs[attr] = ti

        btn_row = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        save_btn = Button(text="💾 Salvar", background_color=COLOR_GREEN)
        close_btn = Button(text="✖ Cancelar", background_color=COLOR_GRAY)
        btn_row.add_widget(save_btn)
        btn_row.add_widget(close_btn)
        content.add_widget(btn_row)

        popup = Popup(title="Chaves de API", content=content, size_hint=(0.95, 0.92), auto_dismiss=False)

        def _save(inst):
            for attr, ti in inputs.items():
                setattr(self, attr, ti.text.strip())
            self._disconnect_client()
            self.save_all_config()
            popup.dismiss()
            self.log_message("✅ Chaves salvas. Reconexão na próxima inicialização.")

        save_btn.bind(on_press=_save)
        close_btn.bind(on_press=lambda x: popup.dismiss())
        popup.open()

    # ═════════════════════════════════════════════════════════════════
    # LOGGING
    # ═════════════════════════════════════════════════════════════════

    def _on_bot_mode_change(self, spinner, mode):
        self.bot_mode = str(mode).strip().upper()
        self.log(f"Bot mode set to {self.bot_mode}")
        # Safety: stop loop when switching modes.
        if getattr(self, "running", False):
            self.running = False
            self.toggle_btn.text = "Start Bot"

    def _on_econo_toggle(self, switch, value):
        self.econo_enabled = bool(value)
        self.log(f"Econo gate {'ON' if self.econo_enabled else 'OFF'}")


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

    # ═════════════════════════════════════════════════════════════════
    # FILTROS POR SÍMBOLO (stepSize + tickSize)
    # ═════════════════════════════════════════════════════════════════

    def _load_symbol_filters(self, sym_info: dict):
        symbol = sym_info["symbol"]
        step = 1.0
        tick = 0.00000001
        trig_protect = None

        for f in sym_info.get("filters", []):
            ft = f.get("filterType")
            if ft == "LOT_SIZE":
                step = float(f.get("stepSize", step))
            elif ft == "PRICE_FILTER":
                tick = float(f.get("tickSize", tick))
            elif "triggerProtect" in f:
                try:
                    trig_protect = float(f.get("triggerProtect"))
                except Exception:
                    pass

        self._filters_cache[symbol] = {"step": step, "tick": tick, "triggerProtect": trig_protect}
        self.log_message(f"   filtros {symbol}: stepSize={step} | tickSize={tick}")

    def _filters(self, symbol: str) -> dict:
        return self._filters_cache.get(symbol, {"step": 1.0, "tick": 0.00000001, "triggerProtect": None})

    def _round_qty(self, symbol: str, raw: float) -> float:
        step = float(self._filters(symbol).get("step", 1.0))
        if step <= 0:
            return float(raw)

        precision = max(0, int(round(-np.log10(step))))
        qty = round(raw - (raw % step), precision)
        return max(qty, step)

    def _round_price(self, symbol: str, raw: float) -> float:
        tick = float(self._filters(symbol).get("tick", 0.00000001))
        if tick <= 0:
            return float(raw)

        precision = max(0, int(round(-np.log10(tick))))
        px = round(raw - (raw % tick), precision)
        return max(px, tick)

    # ═════════════════════════════════════════════════════════════════
    # INICIALIZAÇÃO DE CLIENTES (exclusivo para modo REAL)
    # ═════════════════════════════════════════════════════════════════

    def init_clients(self) -> bool:
        if not HAS_BINANCE:
            self.log_message("❌ python-binance não instalado.", "error")
            return False
        if not self.binance_key or not self.binance_secret:
            self.log_message("⚠️ Chaves Binance ausentes.", "warning")
            return False

        try:
            self.client = Client(self.binance_key, self.binance_secret, testnet=True)
            self.algo = BinanceAlgoREST(self.binance_key, self.binance_secret, testnet=True)

            symbol = self.symbol_input.text.upper()
            info = self.client.futures_exchange_info()
            sym_info = next((s for s in info["symbols"] if s["symbol"] == symbol), None)
            if sym_info is None:
                self.log_message(f"❌ Símbolo inválido: {symbol}", "error")
                self.client = None
                self.algo = None
                return False

            self._load_symbol_filters(sym_info)

            lev = int(self.leverage_slider.value)
            self.client.futures_change_leverage(symbol=symbol, leverage=lev)

            bal_list = self.client.futures_account_balance()
            bal = float(next((b["balance"] for b in bal_list if b["asset"] == "USDT"), 0))
            self.initial_balance = bal
            self.peak_balance = bal
            self.balance = bal

            self.log_message(f"✅ Binance conectado [TESTNET] | {symbol} | Saldo: ${bal:.2f} USDT")
        except Exception as e:
            self.log_message(f"❌ Erro Binance: {e}", "error")
            self.client = None
            self.algo = None
            return False

        if HAS_ETHERSCAN and self.etherscan_key:
            try:
                self.eth_client = Etherscan(self.etherscan_key)
                self.log_message("✅ Etherscan conectado.")
            except Exception as e:
                self.log_message(f"⚠️ Etherscan: {e}", "warning")

        if HAS_SOLANA and self.solana_rpc:
            try:
                self.solana_client = SolanaClient(self.solana_rpc)
                self.log_message("✅ Solana RPC conectado.")
            except Exception as e:
                self.log_message(f"⚠️ Solana: {e}", "warning")

        return True

    # ═════════════════════════════════════════════════════════════════
    # NOTÍCIAS
    # ═════════════════════════════════════════════════════════════════

    def fetch_news(self, instance=None):
        def _run():
            try:
                params = {"public": "true", "kind": "news", "currencies": "BTC,ETH,PEPE"}
                if self.cryptopanic_key:
                    params["auth_token"] = self.cryptopanic_key
                resp = self.http.get("https://cryptopanic.com/api/v1/posts/", params=params, timeout=10)
                if resp.status_code == 200:
                    items = resp.json().get("results", [])[:10]
                    text = "[b]📰 Notícias Cripto[/b]\n\n"
                    for item in items:
                        v = item.get("votes", {})
                        ico = "🟢" if v.get("positive", 0) > v.get("negative", 0) else ("🔴" if v.get("negative", 0) > v.get("positive", 0) else "⚪")
                        src = item.get("source", {}).get("title", "")
                        text += f"{ico} [b]{src}[/b]: {item.get('title', '')}\n\n"
                    Clock.schedule_once(lambda dt: setattr(self.news_label, "text", text))
                else:
                    Clock.schedule_once(lambda dt: setattr(self.news_label, "text", f"Erro HTTP {resp.status_code}"))
            except Exception as e:
                Clock.schedule_once(lambda dt: setattr(self.news_label, "text", f"Erro: {e}"))

        threading.Thread(target=_run, daemon=True).start()

    # ═════════════════════════════════════════════════════════════════
    # DETECÇÃO DE WHALES
    # ═════════════════════════════════════════════════════════════════

    def check_whales(self, instance=None):
        def _run():
            alerts = []
            if self.client:
                try:
                    trades = self.client.futures_recent_trades(symbol=self.symbol_input.text.upper(), limit=100)
                    for t in trades:
                        usd = float(t["qty"]) * float(t["price"])
                        if usd > WHALE_USD_THRESHOLD:
                            s = "🟢 COMPRA" if t.get("isBuyerMaker") else "🔴 VENDA"
                            alerts.append(f"🐳 Exchange {s}: ${usd:,.0f}")
                            break
                except Exception as e:
                    self.log_message(f"Whale exchange: {e}", "warning")

            if self.eth_client:
                try:
                    txs = self.eth_client.get_erc20_token_transfer_events_by_contract_address_paginated(
                        contract_address=PEPE_ETH_CONTRACT,
                        page=1, offset=10, sort="desc"
                    )
                    for tx in txs:
                        val = int(tx.get("value", 0)) / 1e18
                        if val > 1_000_000_000:
                            alerts.append(f"🐳 ETH Transfer: {val/1e9:.1f}B PEPE")
                            break
                except Exception as e:
                    self.log_message(f"Whale ETH: {e}", "warning")

            if alerts:
                self.log_message("🚨 WHALE ALERT:\n" + "\n".join(alerts))
                if HAS_PLYER:
                    try:
                        notification.notify(title="Whale Hunter", message="Atividade de whale!", timeout=5)
                    except Exception:
                        pass
            else:
                self.log_message("📊 Nenhuma movimentação de whale relevante.")

        threading.Thread(target=_run, daemon=True).start()

    def _detect_whale_fast(self) -> bool:
        if self.eth_client:
            try:
                txs = self.eth_client.get_erc20_token_transfer_events_by_contract_address_paginated(
                    contract_address=PEPE_ETH_CONTRACT,
                    page=1, offset=5, sort="desc"
                )
                for tx in txs:
                    if int(tx.get("value", 0)) / 1e18 > 1_000_000_000:
                        return True
            except Exception:
                pass
        return False

    # ═════════════════════════════════════════════════════════════════
    # ORDER BOOK
    # ═════════════════════════════════════════════════════════════════

    def monitor_order_book(self) -> bool:
        if not self.client:
            return False
        try:
            book = self.client.futures_order_book(symbol=self.symbol_input.text.upper(), limit=20)
            bids = pd.DataFrame(book["bids"], columns=["price", "qty"]).astype(float)
            asks = pd.DataFrame(book["asks"], columns=["price", "qty"]).astype(float)
            bt, at = bids["qty"].sum(), asks["qty"].sum()
            total = bt + at
            imb = (bt - at) / total if total > 0 else 0.0
            mb, ma = bids["qty"].mean(), asks["qty"].mean()
            fake_wall = (
                abs(imb) > 0.3
                or (mb > 0 and any(bids["qty"] > mb * 5))
                or (ma > 0 and any(asks["qty"] > ma * 5))
            )
            ic = "green" if imb > 0.1 else ("red" if imb < -0.1 else "white")
            fc = "red" if fake_wall else "green"
            text = f"[b]📊 Order Book — {self.symbol_input.text.upper()}[/b]\n"
            text += f"Imbalance: [color={ic}]{imb:.2%}[/color]  Fake Wall: [color={fc}]{'SIM 🚨' if fake_wall else 'NÃO ✅'}[/color]\n\n"
            text += "[b][color=green]BIDS[/color][/b]\n"
            for _, row in bids.head(7).iterrows():
                text += f"  {row['price']:.8f}  |  {row['qty']:.0f}\n"
            text += "\n[b][color=red]ASKS[/color][/b]\n"
            for _, row in asks.head(7).iterrows():
                text += f"  {row['price']:.8f}  |  {row['qty']:.0f}\n"
            self.order_book_text = text
            return fake_wall
        except Exception as e:
            self.log_message(f"Order book: {e}", "warning")
            return False

    # ═════════════════════════════════════════════════════════════════
    # DADOS HISTÓRICOS E INDICADORES
    # ═════════════════════════════════════════════════════════════════

    def _klines_to_df(self, klines) -> pd.DataFrame:
        cols = ["timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_av", "trades", "tb_base_av", "tb_quote_av", "ignore"]
        df = pd.DataFrame(klines, columns=cols)
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        if HAS_TALIB:
            df["atr"] = talib.ATR(df["high"].values, df["low"].values, df["close"].values, timeperiod=14)
        else:
            df["atr"] = (df["high"] - df["low"]).rolling(14).mean()
        return df

    def get_historical_data(self, limit: int = 150) -> Optional[pd.DataFrame]:
        try:
            klines = self.client.futures_klines(
                symbol=self.symbol_input.text.upper(),
                interval=KLINE_INTERVAL_5MINUTE,
                limit=limit,
            )
            return self._klines_to_df(klines)
        except Exception as e:
            self.log_message(f"Histórico (auth): {e}", "error")
            return None


    # ─────────────────────────────────────────────────────────────────
    # CROSS_HEDGE: Polymarket signals (Gamma API) + Binance hedge (stub)
    # ─────────────────────────────────────────────────────────────────

    def _fetch_polymarket_markets(self, limit=50):
        url = "https://gamma-api.polymarket.com/markets"
        params = {
            "active": "true",
            "closed": "false",
            "archived": "false",
            "limit": str(int(limit)),
            "offset": "0",
        }
        try:
            r = requests.get(url, params=params, timeout=8)
            if r.status_code != 200:
                return []
            data = r.json()
            if isinstance(data, list):
                return data
            # some endpoints wrap in {"markets": [...]}
            if isinstance(data, dict) and "markets" in data:
                return data.get("markets") or []
            return []
        except Exception:
            return []

    def _crosshedge_tick(self, symbol, df, econo):
        # Goal: surface potential Polymarket markets for the current symbol.
        # Execution is intentionally conservative by default (signal-only),
        # because Polymarket order routing depends on wallet/rpc/CTF contracts.
        now = time.time()
        if not hasattr(self, "_poly_cache"):
            self._poly_cache = {"t": 0, "markets": []}
        if now - self._poly_cache["t"] > 30:
            self._poly_cache["markets"] = self._fetch_polymarket_markets(limit=60)
            self._poly_cache["t"] = now

        token = symbol.replace("USDT", "").upper()
        markets = self._poly_cache.get("markets") or []
        if not markets:
            self.log_message("CROSS_HEDGE: sem mercados do Gamma API.", "warning")
            return

        # Filter by keyword. Keep it simple: question/title fields vary by market type.
        hits = []
        for m in markets:
            txt = (m.get("question") or m.get("title") or m.get("description") or "").upper()
            if token in txt:
                hits.append(m)

        if not hits:
            self.log_message(f"CROSS_HEDGE: nenhum mercado encontrado para {token}.", "info")
            return

        # Sort by volume/liquidity if available
        def vol_key(m):
            for k in ["volumeNum", "volume", "liquidityNum", "liquidity"]:
                v = m.get(k)
                try:
                    return float(v)
                except Exception:
                    continue
            return 0.0

        hits.sort(key=vol_key, reverse=True)
        top = hits[:3]

        h = econo.get("hurst", float("nan")) if isinstance(econo, dict) else float("nan")
        da = econo.get("mfdfa_delta_alpha", float("nan")) if isinstance(econo, dict) else float("nan")
        status = "OK" if (isinstance(econo, dict) and econo.get("ok", True)) else "BLOCK"
        self.log_message(f"CROSS_HEDGE [{token}] Econo {status} | H={h:.2f} dα={da:.2f}", "info")

        for m in top:
            q = (m.get("question") or m.get("title") or "—")
            mid = m.get("id") or m.get("conditionId") or "—"
            self.log_message(f"  • {mid}: {q[:90]}", "info")

        # TODO (live): execute Polymarket trade + Binance hedge.
        # Default behavior is signal-only.

    # ─────────────────────────────────────────────────────────────────
    # CROSS_MARGIN: basic scaffolding (signal + paper sim; live stub)
    # ─────────────────────────────────────────────────────────────────

    def _crossmargin_tick(self, symbol, df, econo, current_price):
        # CROSS_MARGIN (scaffolding):
        # - Reuse the same signal stack (sentiment + predictors + econo gate).
        # - Default to signal-only to avoid accidental live trades on SAPI.
        predicted_price = self.predict_price(df)
        sentiment = self.get_sentiment()

        # Orderbook heuristics (from futures mode)
        fake_wall = self.monitor_order_book(symbol)
        whale = self.detect_whale()

        # Analytics (public endpoints)
        funding_rate = None
        ls_ratio = 1.0
        try:
            if hasattr(self, "analytics") and self.analytics:
                premium = self.analytics.premium_index(symbol)
                if premium and "lastFundingRate" in premium:
                    funding_rate = float(premium["lastFundingRate"])
                lsr = self.analytics.long_short_ratio(symbol, period="5m")
                if lsr and "longShortRatio" in lsr:
                    ls_ratio = float(lsr["longShortRatio"])
        except Exception:
            pass

        short_ema, long_ema, rsi, atr, vol_spike, fat_tails, econo2 = self.calculate_indicators(df)
        if isinstance(econo2, dict):
            econo = econo2

        # Balance (paper): use the paper wallet; (live): conservative placeholder
        bal = 1000.0
        try:
            if getattr(self, "paper_trade", True) and hasattr(self, "paper_wallet"):
                bal = float(self.paper_wallet.get_balance())
        except Exception:
            pass

        side, qty, stop_dist, reason = self.decide_trade(
            short_ema, long_ema, rsi, atr, vol_spike, fat_tails, econo,
            sentiment, predicted_price, current_price,
            bal, fake_wall, whale,
            funding_rate=funding_rate,
            long_short_ratio=ls_ratio,
        )
        if not side:
            return

        self.log_message(f"CROSS_MARGIN SIGNAL {side} {symbol} | qty≈{qty:.4f} | {reason}", "info")
        if not getattr(self, "paper_trade", True):
            self.log_message("CROSS_MARGIN live: stub (implementar SAPI /margin/order).", "warning")
    def _fetch_public_klines(self, symbol: str, limit: int = 150) -> Optional[pd.DataFrame]:
        try:
            resp = self.http.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": symbol, "interval": "5m", "limit": limit},
                timeout=10,
            )
            resp.raise_for_status()
            return self._klines_to_df(resp.json())
        except Exception as e:
            self.log_message(f"Klines públicos: {e}", "warning")
            return None

    def calculate_indicators(self, df: pd.DataFrame):
        try:
            close = df["close"].values.astype(float)
            short_ema = df["close"].ewm(span=int(self.ema_short_slider.value), adjust=False).mean().iloc[-1]
            long_ema = df["close"].ewm(span=int(self.ema_long_slider.value), adjust=False).mean().iloc[-1]
            if HAS_TALIB:
                rsi = float(talib.RSI(close, timeperiod=14)[-1])
            else:
                d = df["close"].diff()
                gain = d.clip(lower=0).rolling(14).mean()
                loss = (-d.clip(upper=0)).rolling(14).mean()
                rsi = float((100 - 100 / (1 + gain / (loss + 1e-9))).iloc[-1])
            atr = float(df["atr"].iloc[-1]) if not pd.isna(df["atr"].iloc[-1]) else 0.0
            vol_sma = df["volume"].rolling(20).mean().iloc[-1]
            vol_spike = float(df["volume"].iloc[-1]) > float(vol_sma) * 1.5
            returns = df["close"].pct_change().dropna()
            kurt = float(returns.kurtosis()) if len(returns) > 4 else 0.0
            fat_tails = bool(kurt > 3.0)
            econo = self.econo_analyzer.analyze(close) if hasattr(self, "econo_analyzer") else {"ok": False, "reason": "no_analyzer"}
            return short_ema, long_ema, rsi, atr, vol_spike, fat_tails, econo
        except Exception as e:
            self.log_message(f"Indicadores: {e}", "error")
            return None, None, None, None, False, False, {"ok": False, "reason": "indicators_error"}
    def predict_price(self, df: pd.DataFrame) -> float:
        if not HAS_SKLEARN or self.model is None:
            return float(df["close"].iloc[-1])
        try:
            closes = df["close"].values.astype(float)
            if len(closes) < 10:
                return float(closes[-1])
            X = np.arange(len(closes), dtype=float).reshape(-1, 1)
            y = np.log(closes)
            self.model.fit(X, y)
            pred = float(np.exp(self.model.predict([[float(len(closes))]])[0]))
            return pred
        except Exception:
            return float(df["close"].iloc[-1])

    def get_sentiment(self) -> str:
        try:
            r = self.http.get("https://api.alternative.me/fng/?limit=1", timeout=5)
            return r.json()["data"][0]["value_classification"]
        except Exception:
            return "Neutral"

    # ═════════════════════════════════════════════════════════════════
    # POSIÇÕES
    # ═════════════════════════════════════════════════════════════════

    def _refresh_positions(self):
        if self.paper_trade:
            self._render_paper_positions()
            return
        if not self.client:
            return
        try:
            all_pos = self.client.futures_position_information()
            active = [p for p in all_pos if float(p["positionAmt"]) != 0]
            if not active:
                text = "Sem posições abertas."
            else:
                text = "[b]Posições Abertas — TESTNET[/b]\n\n"
                for p in active:
                    amt = float(p["positionAmt"])
                    ep = float(p["entryPrice"])
                    upnl = float(p["unRealizedProfit"])
                    liq = float(p.get("liquidationPrice") or 0.0)
                    side = "🟢 LONG" if amt > 0 else "🔴 SHORT"
                    col = "green" if upnl >= 0 else "red"
                    text += (
                        f"[b]{p['symbol']}[/b] {side}\n"
                        f"  Qtd: {abs(amt)} | Entrada: ${ep:.8f}\n"
                        f"  PnL: [color={col}]${upnl:.4f}[/color] | Liq: ${liq:.4f}\n\n"
                    )
            Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))
            self.open_positions = active
            self.pnl = sum(float(p["unRealizedProfit"]) for p in active)
        except Exception as e:
            self.log_message(f"Posições: {e}", "error")

    def _render_paper_positions(self):
        pw = self.paper_wallet
        pw.mark_to_market(self.current_price)
        self.pnl = pw.pnl
        self.balance = pw.balance
        if not pw.positions:
            text = f"[b]Paper Wallet[/b]\nSaldo: ${pw.balance:.2f} USDT\nSem posições abertas."
        else:
            text = f"[b]Paper Wallet[/b]\nSaldo: ${pw.balance:.2f} USDT\n\n"
            for pos in pw.positions:
                diff = (self.current_price - pos.entry_price) if pos.side == SIDE_BUY else (pos.entry_price - self.current_price)
                upnl = diff * pos.qty
                col = "green" if upnl >= 0 else "red"
                text += (
                    f"[b]{pos.symbol}[/b] {'🟢 LONG' if pos.side == SIDE_BUY else '🔴 SHORT'}\n"
                    f"  Qtd: {pos.qty:.6f} | Entrada: ${pos.entry_price:.8f}\n"
                    f"  Stop: ${pos.stop_price:.8f} | Trail: {pos.trail_pct:.1f}%\n"
                    f"  PnL: [color={col}]${upnl:.4f}[/color]\n\n"
                )
        Clock.schedule_once(lambda dt: setattr(self.positions_label, "text", text))

    # ── Fechar tudo ───────────────────────────────────────────────

    def _confirm_close_all(self, instance=None):
        content = BoxLayout(orientation="vertical", spacing=10, padding=10)
        content.add_widget(
            Label(
                text="Fechar TODAS as posições?\nOrdens pendentes (trailing, stop)\n"
                     "também serão canceladas antes do fechamento.",
                halign="center",
            )
        )
        btns = BoxLayout(size_hint=(1, None), height=50, spacing=8)
        yes = Button(text="✔ Confirmar", background_color=COLOR_RED)
        no = Button(text="✖ Cancelar", background_color=COLOR_GRAY)
        btns.add_widget(yes)
        btns.add_widget(no)
        content.add_widget(btns)
        popup = Popup(title="Fechar tudo", content=content, size_hint=(0.85, 0.44), auto_dismiss=False)
        yes.bind(on_press=lambda x: (self._close_all_positions(), popup.dismiss()))
        no.bind(on_press=lambda x: popup.dismiss())
        popup.open()

    def _close_all_positions(self):
        def _run():
            if self.paper_trade:
                realized = self.paper_wallet.close_all(self.current_price)
                self.log_message(f"🧪 [PAPER] Tudo fechado. PnL realizado: ${realized:.4f} | Saldo: ${self.paper_wallet.balance:.2f}")
                threading.Thread(target=self._render_paper_positions, daemon=True).start()
                return

            if not self.client:
                return

            symbol = self.symbol_input.text.upper()

            # cancela ordens normais
            try:
                self.client.futures_cancel_all_open_orders(symbol=symbol)
                self.log_message(f"🗑 Ordens pendentes canceladas ({symbol})")
            except Exception as e:
                self.log_message(f"Aviso ao cancelar ordens: {e}", "warning")

            # cancela ALGO orders (condicionais)
            if self.algo:
                try:
                    self.algo.cancel_all_algo_open_orders(symbol)
                    self.log_message(f"🗑 Algo orders pendentes canceladas ({symbol})")
                except Exception as e:
                    self.log_message(f"Aviso ao cancelar algo orders: {e}", "warning")

            # fecha posições ativas
            for pos in self.open_positions:
                try:
                    amt = float(pos["positionAmt"])
                    if amt == 0:
                        continue
                    side = SIDE_SELL if amt > 0 else SIDE_BUY
                    self.client.futures_create_order(
                        symbol=pos["symbol"],
                        side=side,
                        type=ORDER_TYPE_MARKET,
                        quantity=abs(amt),
                        reduceOnly=True,
                    )
                    self.log_message(f"🔒 Posição fechada: {pos['symbol']}")
                except Exception as e:
                    self.log_message(f"Erro ao fechar {pos['symbol']}: {e}", "error")

            threading.Thread(target=self._refresh_positions, daemon=True).start()

        threading.Thread(target=_run, daemon=True).start()

    # ═════════════════════════════════════════════════════════════════
    # DECISÃO DE TRADE
    # ═════════════════════════════════════════════════════════════════

    def decide_trade(
        self,
        short_ema, long_ema, rsi, atr, vol_spike, fat_tails, econo,
        sentiment, predicted_price, current_price,
        balance, fake_wall, whale_detected,
        funding_rate: Optional[float] = None,
        long_short_ratio: Optional[float] = None,
    ):
        risk_usd = balance * (float(self.risk_pct_slider.value) / 100.0)
        stop_dist = max(atr * ATR_STOP_MULT, current_price * 0.005)
        # ── Econophysics gate + sizing adjustments ─────────────
        if getattr(self, "econo_enabled", True) and isinstance(econo, dict) and econo:
            if not econo.get("ok", True):
                reasons = ",".join(econo.get("reasons", []))
                return None, 0, None, f"🧠 Econo blocked ({reasons})"
            # Apply stop/risk multipliers (safer under heavy tails)
            stop_dist *= float(econo.get("stop_mult", 1.0))
            risk_usd *= float(econo.get("risk_mult", 1.0))
        raw_qty = risk_usd / stop_dist if stop_dist > 0 else 0.0

        rsi_ob = float(self.rsi_ob_slider.value)
        rsi_os = float(self.rsi_os_slider.value)
        bias = "NEUTRAL"
        if sentiment in ("Greed", "Extreme Greed"):
            bias = "LONG"
        elif sentiment in ("Fear", "Extreme Fear"):
            bias = "SHORT"

        # simples "crowded trade" filter (não muda sua lógica, só protege)
        crowded_long = (funding_rate is not None and funding_rate > 0.0001) and (long_short_ratio is not None and long_short_ratio > 1.15)
        crowded_short = (funding_rate is not None and funding_rate < -0.0001) and (long_short_ratio is not None and long_short_ratio < 0.85)

        if whale_detected and not crowded_long:
            return SIDE_BUY, raw_qty, stop_dist, "🐳 Front-run: Whale"
        if vol_spike and fat_tails and rsi < rsi_ob and not crowded_long:
            return SIDE_BUY, raw_qty, stop_dist, "🚀 Pump antecipado"
        if fake_wall and rsi > rsi_ob and not crowded_short:
            return SIDE_SELL, raw_qty, stop_dist, "🔄 Contrarian: Fake wall + RSI alto"

        if (short_ema > long_ema and rsi < rsi_ob and predicted_price > current_price and bias != "SHORT" and not crowded_long):
            return SIDE_BUY, raw_qty, stop_dist, "📈 LONG: EMA + RSI + Previsão"
        if (short_ema < long_ema and rsi > rsi_os and predicted_price < current_price and bias != "LONG" and not crowded_short):
            return SIDE_SELL, raw_qty, stop_dist, "📉 SHORT: EMA + RSI + Previsão"

        return None, 0.0, 0.0, "⏳ Sem sinal claro"

    # ═════════════════════════════════════════════════════════════════
    # EXECUÇÃO DE ORDEM
    # ═════════════════════════════════════════════════════════════════

    def execute_trade(self, side: str, raw_qty: float, entry_price: float, stop_dist: float):
        symbol = self.symbol_input.text.upper()
        lev = int(self.leverage_slider.value)
        trail = max(BINANCE_TRAIL_MIN, min(BINANCE_TRAIL_MAX, float(self.trailing_pct_slider.value)))

        # ── PAPER ────────────────────────────────────────────────
        if self.paper_trade:
            qty = float(raw_qty)
            stop_price = (entry_price - stop_dist) if side == SIDE_BUY else (entry_price + stop_dist)
            pos = PaperPosition(
                symbol=symbol,
                side=side,
                qty=qty,
                entry_price=entry_price,
                stop_price=stop_price,
                trail_pct=trail,
            )
            self.paper_wallet.open_position(pos)
            self.log_message(f"🧪 [PAPER] {side} {qty:.6f} {symbol} @ ${entry_price:.8f} | Stop: ${stop_price:.8f} | Trail: {trail}%")
            self.last_trade_time = time.time()
            return

        # ── REAL (TESTNET) ───────────────────────────────────────
        try:
            if not self.client:
                raise RuntimeError("Cliente Binance não inicializado.")
            if not self.algo:
                raise RuntimeError("AlgoService não inicializado.")

            self.client.futures_change_leverage(symbol=symbol, leverage=lev)

            # garante filtros para qualquer símbolo
            info = self.client.futures_exchange_info()
            sym_info = next((s for s in info["symbols"] if s["symbol"] == symbol), None)
            if sym_info is None:
                self.log_message(f"❌ Símbolo inválido: {symbol}", "error")
                return
            self._load_symbol_filters(sym_info)

            qty = self._round_qty(symbol, raw_qty)
            if qty <= 0:
                self.log_message("⚠️ Qty = 0 após arredondamento.", "warning")
                return

            # 1) Entrada a mercado
            self.client.futures_create_order(symbol=symbol, side=side, type=ORDER_TYPE_MARKET, quantity=qty)
            self.log_message(f"✅ ORDEM [TESTNET]: {side} {qty} {symbol} @ ${entry_price:.8f} | {lev}x")

            close_side = SIDE_SELL if side == SIDE_BUY else SIDE_BUY

            # 2) Limpa ordens normais + algos antes de criar novas (evita limites)
            try:
                self.client.futures_cancel_all_open_orders(symbol=symbol)
            except Exception:
                pass

            try:
                self.algo.cancel_all_algo_open_orders(symbol)
                self.log_message(f"🗑 Algo orders canceladas ({symbol})")
            except Exception as e:
                self.log_message(f"Aviso ao cancelar algo orders: {e}", "warning")

            # 3) STOP + TRAILING via Algo Service (condicionais)
            stop_price_raw = (entry_price - stop_dist) if side == SIDE_BUY else (entry_price + stop_dist)
            stop_price = self._round_price(symbol, stop_price_raw)

            # STOP_MARKET (CONDITIONAL)
            self.algo.new_algo_order(
                algoType="CONDITIONAL",
                symbol=symbol,
                side=close_side,
                type="STOP_MARKET",
                quantity=str(qty),
                triggerPrice=str(stop_price),
                workingType="MARK_PRICE",
                reduceOnly="true",
                newOrderRespType="RESULT",
            )
            self.log_message(f"   Stop (ALGO) triggerPrice: ${stop_price:.8f} (MARK_PRICE)")

            # TRAILING_STOP_MARKET (CONDITIONAL)
            self.algo.new_algo_order(
                algoType="CONDITIONAL",
                symbol=symbol,
                side=close_side,
                type="TRAILING_STOP_MARKET",
                quantity=str(qty),
                callbackRate=str(trail),
                workingType="CONTRACT_PRICE",
                reduceOnly="true",
                newOrderRespType="RESULT",
            )
            self.log_message(f"   Trailing (ALGO): {trail}%")

            self.last_trade_time = time.time()

        except Exception as e:
            self.log_message(f"❌ Erro na ordem: {e}", "error")

    # ═════════════════════════════════════════════════════════════════
    # PROTEÇÕES
    # ═════════════════════════════════════════════════════════════════

    def _check_drawdown(self, balance: float) -> bool:
        if self.initial_balance <= 0:
            return False
        dd = (self.initial_balance - balance) / self.initial_balance
        if dd >= MAX_DRAWDOWN_PCT:
            self.log_message(f"🛑 Drawdown {dd:.1%} ≥ {MAX_DRAWDOWN_PCT:.0%}. Bot pausado.", "error")
            return True
        return False

    def _within_trading_hours(self) -> bool:
        if self.operate_24h_switch.active:
            return True
        h = datetime.now().hour
        sh = int(self.start_hour_spinner.text)
        eh = int(self.end_hour_spinner.text)
        return (sh <= h <= eh) if sh <= eh else (h >= sh or h <= eh)

    # ═════════════════════════════════════════════════════════════════
    # LOOP PRINCIPAL
    # ═════════════════════════════════════════════════════════════════

    def bot_loop(self):
        retry_delay = 30
        while not self._stop_event.is_set():
            try:
                # paper nunca inicializa Binance
                if not self.paper_trade and self.client is None:
                    if not self.init_clients():
                        self.log_message(f"⏳ Reconectando em {retry_delay}s...")
                        self._stop_event.wait(retry_delay)
                        retry_delay = min(retry_delay * 2, 300)
                        continue
                    retry_delay = 30

                if not self._within_trading_hours():
                    self.log_message("🕐 Fora do horário de operação. Aguardando...")
                    self._stop_event.wait(60)
                    continue

                elapsed = time.time() - self.last_trade_time
                if elapsed < COOLDOWN_SECONDS and self.last_trade_time > 0:
                    self.log_message(f"⏱ Cooldown: {COOLDOWN_SECONDS - int(elapsed)}s restantes.")
                    self._stop_event.wait(10)
                    continue

                symbol = self.symbol_input.text.upper()

                fake_wall = self.monitor_order_book() if (not self.paper_trade) else False

                df = self._fetch_public_klines(symbol) if self.paper_trade else self.get_historical_data()
                if df is None or df.empty:
                    self._stop_event.wait(30)
                    continue

                short_ema, long_ema, rsi, atr, vol_spike, fat_tails, econo = self.calculate_indicators(df)
                if short_ema is None:
                    self._stop_event.wait(30)
                    continue

                current_price = float(df["close"].iloc[-1])
                self.current_price = current_price
                self.current_rsi = float(rsi)
                self.current_volume = float(df["volume"].iloc[-1])


                # Update econo label (UI thread)
                if hasattr(self, "econo_lbl") and isinstance(econo, dict):
                    h = econo.get("hurst", float("nan"))
                    da = econo.get("mfdfa_delta_alpha", float("nan"))
                    ent = econo.get("entropy", float("nan"))
                    al = econo.get("tail_alpha", float("nan"))
                    status = "OK" if econo.get("ok", True) else "BLOCK"
                    txt = f"Econo: H={h:.2f} dα={da:.2f} Ent={ent:.2f} α={al:.2f} {status}"
                    Clock.schedule_once(lambda dt, t=txt: setattr(self.econo_lbl, "text", t))

                # Branch modes
                mode = str(getattr(self, "bot_mode", "FUTURES")).upper()
                if mode == "CROSS_HEDGE":
                    self._crosshedge_tick(symbol, df, econo)
                    time.sleep(UPDATE_INTERVAL)
                    continue
                if mode == "CROSS_MARGIN":
                    self._crossmargin_tick(symbol, df, econo, current_price)
                    time.sleep(UPDATE_INTERVAL)
                    continue
                predicted_price = self.predict_price(df)
                sentiment = self.get_sentiment()

                # Analytics (público)
                funding_rate = None
                ls_ratio = None
                pi = self.analytics.premium_index(symbol)
                if pi:
                    try:
                        funding_rate = float(pi.get("lastFundingRate", 0.0))
                    except Exception:
                        pass
                ls = self.analytics.global_long_short_ratio(symbol, period="5m")
                if ls:
                    try:
                        ls_ratio = float(ls.get("longShortRatio", 0.0))
                    except Exception:
                        pass

                # Saldo
                if self.paper_trade:
                    self.paper_wallet.mark_to_market(current_price)
                    closed = self.paper_wallet.check_stops(current_price)
                    for c in closed:
                        self.log_message(f"🧪 [PAPER] Stop atingido: {c.symbol} | Saldo: ${self.paper_wallet.balance:.2f}")
                    balance = self.paper_wallet.balance
                    self.balance = balance
                    self.pnl = self.paper_wallet.pnl
                else:
                    try:
                        bals = self.client.futures_account_balance()
                        balance = float(next((b["balance"] for b in bals if b["asset"] == "USDT"), 0))
                        self.balance = balance
                    except Exception as e:
                        self.log_message(f"Saldo: {e}", "warning")
                        balance = self.balance

                if balance < MIN_BALANCE_USDT:
                    self.log_message(f"⚠️ Saldo ${balance:.2f} < mínimo ${MIN_BALANCE_USDT}")
                    self._stop_event.wait(60)
                    continue

                if not self.paper_trade and self._check_drawdown(balance):
                    Clock.schedule_once(lambda dt: self.stop_bot())
                    break

                if balance > self.peak_balance:
                    self.peak_balance = balance

                whale = self._detect_whale_fast()

                side, qty, stop_dist, reason = self.decide_trade(
                    short_ema, long_ema, rsi, atr, vol_spike, fat_tails, econo,
                    sentiment, predicted_price, current_price,
                    balance, fake_wall, whale,
                    funding_rate=funding_rate,
                    long_short_ratio=ls_ratio,
                )

                self.last_signal = reason
                if side:
                    self.last_signal_color = COLOR_GREEN if side == SIDE_BUY else COLOR_RED
                    self.log_message(f"📊 SINAL: {reason}")
                    self.execute_trade(side, qty, current_price, stop_dist)
                else:
                    self.last_signal_color = COLOR_GRAY
                    self.log_message(reason)

                threading.Thread(target=self._refresh_positions, daemon=True).start()

                if random.randint(1, 2) == 1:
                    self.fetch_news()

                self._stop_event.wait(UPDATE_INTERVAL)

            except Exception as e:
                self.log_message(f"❌ Loop principal: {e}", "error")
                self._stop_event.wait(60)

    # ═════════════════════════════════════════════════════════════════
    # ATUALIZAÇÃO DE UI
    # ═════════════════════════════════════════════════════════════════

    def update_ui(self, dt):
        self.price_label.text = (f"💰 ${self.current_price:.8f}" if self.current_price else "💰 --")

        rsi_v = float(self.current_rsi) if self.current_rsi else 0.0
        self.rsi_label.text = f"RSI: {rsi_v:.1f}" if rsi_v else "RSI: --"
        self.rsi_label.color = (
            COLOR_RED if rsi_v > float(self.rsi_ob_slider.value)
            else COLOR_GREEN if rsi_v < float(self.rsi_os_slider.value)
            else COLOR_WHITE
        )

        self.volume_label.text = (f"📦 {self.current_volume:,.0f}" if self.current_volume else "📦 --")
        self.pnl_label.text = f"PnL: ${self.pnl:.4f}"
        self.pnl_label.color = COLOR_GREEN if self.pnl >= 0 else COLOR_RED
        self.balance_label.text = f"💵 ${self.balance:.2f}" if self.balance else "💵 --"

        self.signal_label.text = self.last_signal
        self.signal_label.color = self.last_signal_color

        self.pnl_bar.value = max(0, min(200, 100 + self.pnl * 10))
        self.book_label.text = self.order_book_text

    # ═════════════════════════════════════════════════════════════════
    # CONTROLE DO BOT
    # ═════════════════════════════════════════════════════════════════

    def toggle_bot(self, instance=None):
        self.stop_bot() if self.running else self.start_bot()

    def start_bot(self, *args):
        if self.running:
            return
        self.save_all_config()

        if not self.paper_trade:
            if not self.init_clients():
                self.log_message("❌ Conexão falhou. Verifique as chaves.", "error")
                return
        else:
            self.paper_wallet = PaperWallet()
            self.initial_balance = PAPER_WALLET_START
            self.peak_balance = PAPER_WALLET_START
            self.balance = PAPER_WALLET_START
            self.log_message(f"🧪 Paper Trade iniciado | Carteira virtual: ${PAPER_WALLET_START:.0f} USDT")

        self.running = True
        self._stop_event.clear()
        self.update_status("🟢 RUN", COLOR_GREEN)
        self.start_btn.text = "⏸ PAUSAR"
        mode = "PAPER" if self.paper_trade else "REAL"
        self.log_message(f"🚀 Bot iniciado [{mode}] [TESTNET]")

        self.bot_thread = threading.Thread(target=self.bot_loop, daemon=True)
        self.bot_thread.start()

    def stop_bot(self, *args):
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


# ────────────────────────────────────────────────────────────────
# APP KIVY
# ────────────────────────────────────────────────────────────────

class WhaleHunterApp(App):
    def build(self):
        self.title = "Whale Hunter v2.2 🐋"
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
