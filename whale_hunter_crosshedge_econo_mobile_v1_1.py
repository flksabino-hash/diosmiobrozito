"""
Whale Hunter Cross-Hedge Econo v1.1 (RUNNABLE) — Kivy Mobile
- PAPER default.
- Cross-hedge simulator (Polymarket signal + Binance futures hedge placeholder).
- Econophysics gauges (Hurst, Entropy, LLE proxy) + basic risk gates.

IMPORTANT:
- Educational / simulation only. Crypto & prediction markets are high-risk.
- No profit guarantees. Past performance ≠ future results.
"""

import os
import time
import math
import threading
from dataclasses import dataclass, field
from collections import deque
from typing import Dict, Deque, Optional, List, Tuple

import numpy as np
import requests

# ─────────────────────────────────────────────────────────────────────
# Optional: ccxt.pro (WS) / ccxt (REST)
# ─────────────────────────────────────────────────────────────────────
HAS_CCXT_PRO = False
HAS_CCXT = False
try:
    import ccxt.pro as ccxt_pro  # type: ignore
    HAS_CCXT_PRO = True
except Exception:
    try:
        import ccxt  # type: ignore
        HAS_CCXT = True
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────
# Kivy
# ─────────────────────────────────────────────────────────────────────
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.tabbedpanel import TabbedPanel, TabbedPanelItem
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.storage.jsonstore import JsonStore

# ─────────────────────────────────────────────────────────────────────
# Econophysics-ish indicators (lightweight, stable-ish approximations)
# ─────────────────────────────────────────────────────────────────────
def hurst_rs(series: np.ndarray, max_lag: int = 20) -> float:
    """R/S-like slope estimate. Noisy on short series; treated as heuristic."""
    if series is None or len(series) < 60:
        return 0.5
    lags = range(2, max_lag)
    tau = []
    for lag in lags:
        diff = series[lag:] - series[:-lag]
        tau.append(np.std(diff) + 1e-12)
    poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
    h = float(poly[0])
    # clamp to sane bounds
    return float(max(0.0, min(1.0, h)))

def shannon_entropy_returns(prices: np.ndarray, bins: int = 30) -> float:
    """Entropy of returns histogram (more stable than price histogram)."""
    if prices is None or len(prices) < 60:
        return 9.9
    r = np.diff(np.log(prices + 1e-12))
    if len(r) < 10:
        return 9.9
    hist, _ = np.histogram(r, bins=bins, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log(hist + 1e-12)))

def lle_proxy(prices: np.ndarray, k: int = 5) -> float:
    """
    Not a true Lyapunov exponent.
    Proxy: average log growth of k-step absolute return magnitude.
    Negative-ish => 'stable', positive-ish => 'chaotic' (heuristic).
    """
    if prices is None or len(prices) < 80:
        return 0.0
    r = np.abs(np.diff(np.log(prices + 1e-12)))
    if len(r) < (k * 3):
        return 0.0
    a = r[:-k] + 1e-12
    b = r[k:] + 1e-12
    return float(np.mean(np.log(b / a)))

# ─────────────────────────────────────────────────────────────────────
# Paper wallet + position objects
# ─────────────────────────────────────────────────────────────────────
@dataclass
class PaperPosition:
    market_id: str
    symbol: str
    poly_side: str              # "YES"/"NO" semantic, but we keep BUY/SELL for simplicity
    hedge_side: str             # "BUY"/"SELL" on Binance futures (placeholder)
    qty: float
    entry_price: float
    opened_at: float = field(default_factory=time.time)
    meta: str = ""

class PaperWallet:
    def __init__(self, start_usd: float = 1000.0):
        self.balance_usd = float(start_usd)
        self.positions: Dict[str, PaperPosition] = {}
        self.pnl_unreal = 0.0

    def can_open(self, max_positions: int) -> bool:
        return len(self.positions) < int(max_positions)

    def open(self, pos: PaperPosition) -> None:
        self.positions[pos.market_id] = pos

    def mark_to_market(self, prices: Dict[str, float]) -> None:
        total = 0.0
        for p in self.positions.values():
            px = float(prices.get(p.symbol, p.entry_price))
            # This is a *proxy* PnL: uses underlying price move, not polymarket payoff.
            direction = 1.0 if p.poly_side == "BUY" else -1.0
            total += (px - p.entry_price) * p.qty * direction
        self.pnl_unreal = float(total)

# ─────────────────────────────────────────────────────────────────────
# Data worker (background thread)
# ─────────────────────────────────────────────────────────────────────
class DataWorker:
    """
    Background worker that:
    - updates spot prices (BTC/ETH/SOL) from Binance via ccxt.pro (WS) or REST fallback
    - scans Polymarket gamma API for relevant markets
    - computes econo gauges and emits 'trade candidate' events
    """
    def __init__(self):
        self.stop_event = threading.Event()

        # shared state
        self.prices: Dict[str, float] = {}
        self.history: Dict[str, Deque[float]] = {s: deque(maxlen=400) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")}
        self.last_econo: Dict[str, float] = {"H": 0.5, "E": 9.9, "L": 0.0}
        self.last_signal: str = "—"
        self.last_error: str = ""
        self.last_polymarket_seen: str = ""

        # config knobs (safe defaults)
        self.edge_threshold = 0.05
        self.hurst_threshold = 0.55
        self.entropy_threshold = 2.8
        self.lle_threshold = -0.01
        self.max_positions = 3

        # internal
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "WhaleHunterCrossHedgeEcono/1.1"})
        self._ccxt_ex = None

    def start(self) -> None:
        self.stop_event.clear()
        t = threading.Thread(target=self._run_loop, daemon=True)
        t.start()

    def stop(self) -> None:
        self.stop_event.set()
        # best-effort close exchange
        try:
            ex = self._ccxt_ex
            if ex is not None:
                # ccxt.pro has async close; ignore here
                if hasattr(ex, "close"):
                    ex.close()
        except Exception:
            pass

    def _fetch_prices_rest(self) -> None:
        # Binance public spot ticker price endpoint
        # Using REST avoids WS complexities on mobile.
        try:
            r = self._session.get("https://api.binance.com/api/v3/ticker/price", timeout=6)
            r.raise_for_status()
            arr = r.json()
            # map needed symbols quickly
            needed = {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
            for it in arr:
                s = it.get("symbol")
                if s in needed:
                    px = float(it.get("price", 0.0))
                    if px > 0:
                        self.prices[s] = px
                        self.history[s].append(px)
        except Exception as e:
            self.last_error = f"price_rest: {e}"

    def _scan_polymarket(self) -> List[dict]:
        """
        Fetch a small set of markets. Gamma API is public.
        NOTE: schema may change; we keep tolerant parsing.
        """
        try:
            r = self._session.get("https://gamma-api.polymarket.com/markets?active=true&limit=80", timeout=8)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict) and "markets" in data:
                data = data["markets"]
            if not isinstance(data, list):
                return []
            out = []
            for m in data:
                q = str(m.get("question", "")).upper()
                if not q:
                    continue
                # focus: BTC/ETH/SOL short-horizon
                if ("BTC" in q or "ETH" in q or "SOL" in q) and ("MIN" in q or "MINUTE" in q):
                    out.append(m)
            return out[:40]
        except Exception as e:
            self.last_error = f"polymarket: {e}"
            return []

    @staticmethod
    def _parse_base_symbol(question: str) -> Optional[str]:
        q = (question or "").upper()
        # very crude heuristic
        for base in ("BTC", "ETH", "SOL"):
            if base in q:
                return base
        return None

    def _compute_edge_proxy(self, symbol: str, odds_yes: float) -> float:
        """
        Edge proxy:
        - compare 'implied direction' from odds vs recent realized drift.
        - subtract a conservative fee/slippage buffer.
        This is NOT true arbitrage; it's a heuristic filter.
        """
        px = float(self.prices.get(symbol, 0.0))
        hist = np.array(self.history.get(symbol, deque()), dtype=float)
        if px <= 0 or len(hist) < 80:
            return 0.0
        ma = float(np.mean(hist[-20:]))
        real_move = (px - ma) / max(ma, 1e-12)
        implied_move = (odds_yes - 0.5) * 2.0
        fee_buffer = 0.01  # 1% blunt buffer (fees, spreads, lag)
        return float(abs(implied_move - real_move) - fee_buffer)

    def _run_loop(self) -> None:
        """
        Single-thread loop. Every ~10–12s:
        - refresh prices
        - scan polymarket
        - compute gauges for each symbol
        - pick best candidate and publish last_signal + econo metrics
        """
        while not self.stop_event.is_set():
            # 1) prices
            self._fetch_prices_rest()

            # 2) compute econo gauges per symbol (we show BTC as default gauge)
            try:
                btc = np.array(self.history["BTCUSDT"], dtype=float)
                H = hurst_rs(btc)
                E = shannon_entropy_returns(btc)
                L = lle_proxy(btc)
                self.last_econo = {"H": float(H), "E": float(E), "L": float(L)}
            except Exception as e:
                self.last_error = f"econo: {e}"

            # 3) scan polymarket and choose candidate
            markets = self._scan_polymarket()
            best = None
            best_edge = 0.0
            best_meta = ""
            for m in markets:
                q = str(m.get("question", ""))
                base = self._parse_base_symbol(q)
                if not base:
                    continue
                symbol = f"{base}USDT"
                if symbol not in self.prices:
                    continue
                # odds parsing
                yes = m.get("yesPrice", m.get("yes_price", 50))
                try:
                    odds_yes = float(yes) / (100.0 if float(yes) > 1.0 else 1.0)
                except Exception:
                    odds_yes = 0.5
                odds_yes = float(max(0.0, min(1.0, odds_yes)))

                edge = self._compute_edge_proxy(symbol, odds_yes)
                if edge <= best_edge:
                    continue

                hist = np.array(self.history[symbol], dtype=float)
                H = hurst_rs(hist)
                E = shannon_entropy_returns(hist)
                L = lle_proxy(hist)

                if edge > self.edge_threshold and H > self.hurst_threshold and E < self.entropy_threshold and L < self.lle_threshold:
                    best_edge = edge
                    best = m
                    best_meta = f"edge={edge:.1%} H={H:.2f} E={E:.2f} L={L:.3f}"

            if best:
                self.last_polymarket_seen = str(best.get("question", ""))[:80]
                self.last_signal = f"🛡️ CANDIDATE {self._parse_base_symbol(best.get('question',''))} | {best_meta}"
            else:
                self.last_signal = "watching — no confluence"

            # sleep
            for _ in range(12):
                if self.stop_event.is_set():
                    break
                time.sleep(1.0)

# ─────────────────────────────────────────────────────────────────────
# Kivy App
# ─────────────────────────────────────────────────────────────────────
class WhaleHunterCrossHedgeEconoUI(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", **kwargs)

        self.store = JsonStore("crosshedge_config.json")
        self.running = False

        # config
        self.paper_mode = bool(self._g("paper_mode", True))
        self.max_positions = int(self._g("max_positions", 3))
        self.start_balance = float(self._g("start_balance", 1000.0))

        # core objects
        self.wallet = PaperWallet(self.start_balance)
        self.worker = DataWorker()
        self.worker.max_positions = self.max_positions

        # UI state
        self.log_lines: Deque[str] = deque(maxlen=240)

        self._build_ui()

        Clock.schedule_interval(self._tick_ui, 1.0)

    def _g(self, key, default):
        try:
            return self.store.get(key)["value"]
        except Exception:
            return default

    def _s(self, key, value):
        self.store.put(key, value=value)

    def _build_ui(self):
        # Header
        header = BoxLayout(size_hint=(1, 0.08), padding=[10, 4])
        header.add_widget(Label(text="🐋 WHALE HUNTER — CROSS-HEDGE ECONO v1.1", bold=True, font_size="16sp", size_hint=(0.70, 1)))
        self.status_label = Label(text="🔴 OFF", size_hint=(0.15, 1))
        self.mode_label = Label(text="PAPER", size_hint=(0.15, 1))
        header.add_widget(self.status_label)
        header.add_widget(self.mode_label)
        self.add_widget(header)

        # Tabs
        self.tabs = TabbedPanel(do_default_tab=False, size_hint=(1, 0.84))
        self._tab_dash()
        self._tab_econo()
        self._tab_positions()
        self._tab_logs()
        self.add_widget(self.tabs)

        # Controls
        ctrl = BoxLayout(size_hint=(1, 0.08), padding=[10, 6], spacing=8)
        self.start_btn = Button(text="▶ START", size_hint=(0.5, 1))
        self.stop_btn = Button(text="⏹ STOP", size_hint=(0.5, 1))
        self.start_btn.bind(on_press=lambda *_: self.start())
        self.stop_btn.bind(on_press=lambda *_: self.stop())
        ctrl.add_widget(self.start_btn)
        ctrl.add_widget(self.stop_btn)
        self.add_widget(ctrl)

    def _tab_dash(self):
        tab = TabbedPanelItem(text="📊 Dash")
        layout = GridLayout(cols=2, padding=10, spacing=6)

        self.price_btc = Label(text="BTC: --")
        self.price_eth = Label(text="ETH: --")
        self.price_sol = Label(text="SOL: --")
        self.balance_lbl = Label(text=f"Balance: ${self.wallet.balance_usd:,.2f}")
        self.pnl_lbl = Label(text="PnL (proxy): $0.00")
        self.signal_lbl = Label(text="Signal: —")

        for w in (self.price_btc, self.price_eth, self.price_sol, self.balance_lbl, self.pnl_lbl, self.signal_lbl):
            layout.add_widget(w)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _tab_econo(self):
        tab = TabbedPanelItem(text="📈 Econo")
        layout = BoxLayout(orientation="vertical", padding=12, spacing=8)

        self.hurst_bar = ProgressBar(max=1.0, value=0.5, size_hint=(1, 0.12))
        self.hurst_lbl = Label(text="Hurst: 0.50")
        self.ent_lbl = Label(text="Entropy: --")
        self.lle_lbl = Label(text="LLE proxy: --")
        self.err_lbl = Label(text="")

        layout.add_widget(Label(text="Hurst (heuristic persistence)", size_hint=(1, 0.12)))
        layout.add_widget(self.hurst_bar)
        layout.add_widget(self.hurst_lbl)
        layout.add_widget(self.ent_lbl)
        layout.add_widget(self.lle_lbl)
        layout.add_widget(self.err_lbl)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _tab_positions(self):
        tab = TabbedPanelItem(text="📂 Positions")
        layout = BoxLayout(orientation="vertical", padding=10)
        self.pos_lbl = Label(text="No positions.", text_size=(Window.width - 20, None), halign="left", valign="top", size_hint_y=None)
        self.pos_lbl.bind(texture_size=self.pos_lbl.setter("size"))

        scroll = ScrollView()
        scroll.add_widget(self.pos_lbl)
        layout.add_widget(scroll)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def _tab_logs(self):
        tab = TabbedPanelItem(text="🧾 Logs")
        layout = BoxLayout(orientation="vertical", padding=10)
        self.log_lbl = Label(text="", text_size=(Window.width - 20, None), halign="left", valign="top", size_hint_y=None)
        self.log_lbl.bind(texture_size=self.log_lbl.setter("size"))

        scroll = ScrollView()
        scroll.add_widget(self.log_lbl)
        layout.add_widget(scroll)

        tab.add_widget(layout)
        self.tabs.add_widget(tab)

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_lines.appendleft(f"[{ts}] {msg}")

    def start(self):
        if self.running:
            return
        self.running = True
        self.worker.start()
        self.status_label.text = "🟢 ON"
        self.mode_label.text = "PAPER"
        self.log("started worker (paper).")

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.worker.stop()
        self.status_label.text = "🔴 OFF"
        self.log("stopped worker.")

    def _tick_ui(self, dt):
        # prices
        p = self.worker.prices
        self.price_btc.text = f"BTC: {p.get('BTCUSDT', 0):,.2f}" if p.get("BTCUSDT") else "BTC: --"
        self.price_eth.text = f"ETH: {p.get('ETHUSDT', 0):,.2f}" if p.get("ETHUSDT") else "ETH: --"
        self.price_sol.text = f"SOL: {p.get('SOLUSDT', 0):,.2f}" if p.get("SOLUSDT") else "SOL: --"

        # wallet proxy pnl
        self.wallet.mark_to_market(p)
        self.pnl_lbl.text = f"PnL (proxy): ${self.wallet.pnl_unreal:,.2f}"
        self.balance_lbl.text = f"Balance: ${self.wallet.balance_usd:,.2f}"

        # econo gauges (BTC)
        H = self.worker.last_econo.get("H", 0.5)
        E = self.worker.last_econo.get("E", 9.9)
        L = self.worker.last_econo.get("L", 0.0)

        self.hurst_bar.value = float(max(0.0, min(1.0, H)))
        self.hurst_lbl.text = f"Hurst: {H:.3f}  ({'PERSISTENT' if H > self.worker.hurst_threshold else 'WEAK'})"
        self.ent_lbl.text = f"Entropy (returns): {E:.2f}  ({'LOW' if E < self.worker.entropy_threshold else 'HIGH'})"
        self.lle_lbl.text = f"LLE proxy: {L:.4f}  ({'STABLE' if L < self.worker.lle_threshold else 'CHAOTIC'})"
        self.err_lbl.text = f"Last error: {self.worker.last_error}" if self.worker.last_error else ""

        # signal
        self.signal_lbl.text = f"Signal: {self.worker.last_signal}"

        # positions display
        if self.wallet.positions:
            lines = []
            for pos in self.wallet.positions.values():
                lines.append(f"- {pos.symbol} | poly={pos.poly_side} hedge={pos.hedge_side} qty={pos.qty:.6f} entry={pos.entry_price:.2f}")
                if pos.meta:
                    lines.append(f"  {pos.meta}")
            self.pos_lbl.text = "\n".join(lines)
        else:
            self.pos_lbl.text = "No positions."

        # logs
        self.log_lbl.text = "\n".join(list(self.log_lines)[:200])

        # simple auto-paper trade on candidate (optional): keep OFF by default.
        # You can wire this to a button later.

class CrossHedgeEconoApp(App):
    def build(self):
        Window.clearcolor = (0.07, 0.07, 0.11, 1)
        return WhaleHunterCrossHedgeEconoUI()

if __name__ == "__main__":
    CrossHedgeEconoApp().run()
