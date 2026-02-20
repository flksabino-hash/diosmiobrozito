#!/usr/bin/env python3
"""
Prediction Market Backtest Simulator — Offline Backtest of Hypothetical Strategy

This script is an offline, hypothetical backtest sandbox.
It does not connect to exchanges, blockchains, wallets, or any live systems.
No live execution. No keys. No funds. No real-world market interaction.
Any results are synthetic and simulated.

Python: 3.12+
Deps: numpy, pandas, scipy, sympy, matplotlib (all open-source)
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sympy import Symbol, lambdify
from sympy.polys.polyfuncs import interpolate


# =========================
# Config + Utilities
# =========================

@dataclass(frozen=True)
class Thresholds:
    edge_post_costs: float = 0.06  # 6% default threshold (post fees/gas/slip) in "probability points"
    hurst_min: float = 0.55
    shannon_entropy_max: float = 1.45      # lower -> more predictable (for discretized states)
    transfer_entropy_max: float = 0.10     # lower -> less chaotic contagion
    lle_max: float = -0.0005               # negative -> stable-ish (heuristic estimate)
    mf_delta_alpha_max: float = 0.45


@dataclass(frozen=True)
class Costs:
    taker_fee_bps: float = 6.0         # prediction market fee (sim)
    perp_fee_bps: float = 2.0          # hedge fee (sim)
    gas_usd_mean: float = 0.35         # per trade leg, simulated gas/tx cost
    gas_usd_std: float = 0.20
    slippage_bps_mean: float = 3.0
    slippage_bps_std: float = 2.0


@dataclass(frozen=True)
class SimParams:
    seed: int = 7
    assets: Tuple[str, ...] = ("BTC", "ETH", "SOL")

    # timebase
    ms_per_step: int = 10
    total_minutes: int = 240

    # synthetic spot process
    hurst: float = 0.62
    spot_start: Dict[str, float] = None
    sigma_annual: Dict[str, float] = None
    levy_alpha: float = 1.65
    levy_beta: float = 0.0
    engineered_lag_strength: float = 0.12

    # prediction market
    horizon_minutes_min: int = 5
    horizon_minutes_max: int = 15
    oracle_delay_seconds_mean: float = 12.0
    oracle_delay_seconds_std: float = 6.0
    liquidity_depth_threshold: float = 1_000.0
    undervaluation_spike_prob: float = 0.015
    undervaluation_spike_mag: float = 0.11

    # strategy + risk
    risk_per_trade: float = 0.01
    max_positions: int = 3
    allow_chaining: bool = True

    # indicator windows
    dfa_window: int = 360
    indicator_ds_ms: int = 2500
    bins_for_entropy: int = 11

    # econo gate controls
    use_full_mfdfa: bool = False
    mf_qs: Tuple[float, ...] = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)

    # output
    equity_plot: bool = True
    save_trades_csv: bool = True
    trades_csv_path: str = "trades.csv"

    def with_defaults(self) -> "SimParams":
        spot_start = {"BTC": 65000.0, "ETH": 3200.0, "SOL": 140.0}
        sigma_annual = {"BTC": 0.80, "ETH": 1.00, "SOL": 1.20}
        object.__setattr__(self, "spot_start", spot_start)     # type: ignore[misc]
        object.__setattr__(self, "sigma_annual", sigma_annual) # type: ignore[misc]
        return self


def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def bps_to_frac(bps: float) -> float:
    return bps / 10_000.0


# =========================
# Synthetic Generators
# =========================

def generate_fgn_davies_harte(n: int, hurst: float, rng: np.random.Generator) -> np.ndarray:
    if not (0.0 < hurst < 1.0):
        raise ValueError("hurst must be in (0,1)")

    def autocov(k: int) -> float:
        h2 = 2.0 * hurst
        return 0.5 * (abs(k - 1) ** h2 - 2.0 * abs(k) ** h2 + abs(k + 1) ** h2)

    m = 2 * n
    g = np.zeros(m, dtype=np.float64)
    g[0] = autocov(0)
    for k in range(1, n):
        g[k] = autocov(k)
        g[m - k] = g[k]

    lam = np.real(np.fft.fft(g))
    lam = np.maximum(lam, 0.0)

    re = rng.normal(size=m)
    im = rng.normal(size=m)
    w = re + 1j * im
    z = np.fft.ifft(np.sqrt(lam) * w).real[:n]
    z = (z - z.mean()) / (z.std() + 1e-12)
    return z


def generate_levy_stable_noise(n: int, alpha: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    x = stats.levy_stable.rvs(alpha, beta, size=n, random_state=rng)
    x = (x - np.mean(x)) / (np.std(x) + 1e-12)
    return x


def synth_spot_prices(params: SimParams, rng: np.random.Generator) -> pd.DataFrame:
    ms = params.ms_per_step
    total_steps = int((params.total_minutes * 60_000) // ms)
    t = np.arange(total_steps, dtype=np.int64)

    fgn = generate_fgn_davies_harte(total_steps, params.hurst, rng)
    levy = generate_levy_stable_noise(total_steps, params.levy_alpha, params.levy_beta, rng)

    base = 0.65 * fgn + 0.35 * levy
    base = (base - base.mean()) / (base.std() + 1e-12)

    idio = {
        a: (0.8 * generate_fgn_davies_harte(total_steps, clamp(params.hurst - 0.05, 0.05, 0.95), rng)
            + 0.2 * generate_levy_stable_noise(total_steps, params.levy_alpha, params.levy_beta, rng))
        for a in params.assets
    }
    for a in params.assets:
        idio[a] = (idio[a] - idio[a].mean()) / (idio[a].std() + 1e-12)

    lag_btc = 0
    lag_eth = int(1200 // ms)
    lag_sol = int(2500 // ms)
    lags = {"BTC": lag_btc, "ETH": lag_eth, "SOL": lag_sol}

    def shift(arr: np.ndarray, k: int) -> np.ndarray:
        if k <= 0:
            return arr
        out = np.empty_like(arr)
        out[:k] = arr[0]
        out[k:] = arr[:-k]
        return out

    dt_years = (ms / 1000.0) / (365.25 * 24 * 3600)
    df = pd.DataFrame(index=pd.RangeIndex(total_steps, name="step"))
    df["t_ms"] = t * ms

    for a in params.assets:
        sig = params.sigma_annual[a]
        step_vol = sig * math.sqrt(dt_years)

        coupled = base + params.engineered_lag_strength * shift(base, lags[a])
        r = step_vol * (0.75 * coupled + 0.25 * idio[a])

        jump = (rng.random(total_steps) < 0.00025) * rng.normal(0, 8.0, size=total_steps) * step_vol
        r = r + jump

        p0 = params.spot_start[a]
        logp = np.log(p0) + np.cumsum(r)
        df[a] = np.exp(logp)

    return df


# =========================
# Indicators
# =========================

def dfa_hurst(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 64:
        return float("nan")
    x = x - x.mean()
    y = np.cumsum(x)

    n = x.size
    sizes = np.unique(np.floor(np.logspace(np.log10(8), np.log10(max(16, n // 4)), 10)).astype(int))
    Fs: List[float] = []
    Ss: List[float] = []
    for s in sizes:
        k = n // s
        if s < 8 or k < 4:
            continue
        y0 = y[: k * s].reshape(k, s)
        t = np.arange(s, dtype=np.float64)

        t_mean = t.mean()
        denom = np.sum((t - t_mean) ** 2)
        if denom <= 0:
            continue

        y_mean = y0.mean(axis=1, keepdims=True)
        slope = np.sum((t - t_mean) * (y0 - y_mean), axis=1) / denom
        intercept = y_mean.squeeze() - slope * t_mean
        trend = intercept[:, None] + slope[:, None] * t[None, :]
        detr = y0 - trend
        F = np.sqrt(np.mean(detr ** 2))
        if np.isfinite(F) and F > 0:
            Fs.append(float(F))
            Ss.append(float(s))

    if len(Fs) < 4:
        return float("nan")
    slope, _ = np.polyfit(np.log(np.array(Ss)), np.log(np.array(Fs)), 1)
    return float(slope)


def shannon_entropy_discrete(x: np.ndarray, bins: int = 11) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 32:
        return float("nan")
    hist, _ = np.histogram(x, bins=bins, density=False)
    p = hist.astype(np.float64)
    p = p / (p.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p + 1e-12)))


def transfer_entropy_discrete(x: np.ndarray, y: np.ndarray, bins: int = 11, lag: int = 1) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = min(x.size, y.size)
    if n < 128:
        return float("nan")

    x = x[:n]
    y = y[:n]
    yt = y[lag:]
    y1 = y[:-lag]
    x1 = x[:-lag]

    def disc(a: np.ndarray) -> np.ndarray:
        qs = np.quantile(a, np.linspace(0, 1, bins + 1))
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        return np.digitize(a, qs[1:-1])

    yt_d = disc(yt)
    y1_d = disc(y1)
    x1_d = disc(x1)

    from collections import Counter
    c_yty1x = Counter(zip(yt_d, y1_d, x1_d))
    c_y1x = Counter(zip(y1_d, x1_d))
    c_yty1 = Counter(zip(yt_d, y1_d))
    c_y1 = Counter(y1_d)

    N = float(len(yt_d))
    te = 0.0
    for (a, b, c), v in c_yty1x.items():
        p_abc = v / N
        p_a_bc = v / (c_y1x[(b, c)] + 1e-12)
        p_a_b = c_yty1[(a, b)] / (c_y1[b] + 1e-12)
        te += p_abc * math.log((p_a_bc + 1e-12) / (p_a_b + 1e-12))
    return float(te)


def largest_lyapunov_exponent_proxy(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 256:
        return float("nan")

    X = np.column_stack([x[1:-1], x[0:-2]])
    idx = np.linspace(0, X.shape[0] - 1, num=min(400, X.shape[0]), dtype=int)
    Xs = X[idx]

    d0 = []
    d1 = []
    for i in range(len(Xs)):
        diff = X - Xs[i]
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        dist[idx[i]] = np.inf
        j = int(np.argmin(dist))
        d_init = dist[j]
        if not np.isfinite(d_init) or d_init <= 1e-12:
            continue
        if idx[i] + 1 >= X.shape[0] or j + 1 >= X.shape[0]:
            continue
        d_next = np.linalg.norm(X[idx[i] + 1] - X[j + 1])
        if np.isfinite(d_next) and d_next > 1e-12:
            d0.append(d_init)
            d1.append(d_next)

    if len(d0) < 50:
        return float("nan")

    d0a = np.array(d0)
    d1a = np.array(d1)
    return float(np.mean(np.log(d1a) - np.log(d0a)))


# =========================
# Econo Arsenal (robust Hurst + MF-DFA)
# =========================

def hurst_rs_stable_from_returns(
    r: np.ndarray,
    min_lag: int = 8,
    max_lag: int = 64,
    step: int = 2,
    min_windows: int = 6,
) -> Tuple[float, bool]:
    x = np.asarray(r, dtype=float)
    if x.ndim != 1 or len(x) < 120:
        return 0.5, False

    n = len(x)
    max_lag = int(min(max_lag, n // 3))
    if max_lag <= min_lag + 2:
        return 0.5, False

    lags = np.arange(min_lag, max_lag + 1, step, dtype=int)
    rs = []
    used_lags = []

    for lag in lags:
        stride = max(1, lag // 2)
        starts = range(0, n - lag + 1, stride)

        vals = []
        for s in starts:
            sub = x[s:s + lag]
            m = sub.mean()
            y = np.cumsum(sub - m)
            R = float(y.max() - y.min())
            S = float(sub.std(ddof=1))
            if S > 0:
                vals.append(R / S)

        if len(vals) >= min_windows:
            rs.append(float(np.mean(vals)))
            used_lags.append(int(lag))

    if len(rs) < 8:
        return 0.5, False

    used_lags = np.asarray(used_lags, dtype=float)
    rs = np.asarray(rs, dtype=float)

    k = len(rs)
    lo = int(np.floor(0.15 * k))
    hi = int(np.ceil(0.85 * k))
    used_lags_t = used_lags[lo:hi]
    rs_t = rs[lo:hi]
    if len(rs_t) < 6:
        return 0.5, False

    H = float(np.polyfit(np.log(used_lags_t), np.log(rs_t), 1)[0])
    H = float(np.clip(H, 0.0, 1.0))
    return H, True


def mfdfa_delta_alpha(
    r: np.ndarray,
    qs: np.ndarray,
    order: int = 1,
) -> float:
    x = np.asarray(r, dtype=np.float64)
    n = x.size
    if n < 256:
        return float("nan")

    x = x - x.mean()
    y = np.cumsum(x)

    sizes = np.unique(np.floor(np.logspace(np.log10(8), np.log10(max(16, n // 4)), 8)).astype(int))
    sizes = sizes[(sizes >= 8) & (sizes <= n // 3)]
    if sizes.size < 5:
        return float("nan")

    Fq = np.full((sizes.size, qs.size), np.nan, dtype=np.float64)

    for si, s in enumerate(sizes):
        Ns = n // s
        if Ns < 4:
            continue

        idx0 = np.arange(Ns) * s
        idx1 = (n - (np.arange(Ns) + 1) * s)
        seg_starts = np.concatenate([idx0, idx1])

        t = np.arange(s, dtype=np.float64)

        rms = np.empty(seg_starts.size, dtype=np.float64)

        if order == 1:
            t_mean = t.mean()
            denom = np.sum((t - t_mean) ** 2)
            if denom <= 0:
                continue

            for vi, start in enumerate(seg_starts):
                seg = y[start:start + s]
                if seg.size != s:
                    rms[vi] = np.nan
                    continue
                seg_mean = seg.mean()
                slope = np.sum((t - t_mean) * (seg - seg_mean)) / denom
                intercept = seg_mean - slope * t_mean
                detr = seg - (intercept + slope * t)
                rms[vi] = math.sqrt(float(np.mean(detr * detr)) + 1e-24)
        else:
            for vi, start in enumerate(seg_starts):
                seg = y[start:start + s]
                if seg.size != s:
                    rms[vi] = np.nan
                    continue
                coeffs = np.polyfit(t, seg, order)
                trend = np.polyval(coeffs, t)
                detr = seg - trend
                rms[vi] = math.sqrt(float(np.mean(detr * detr)) + 1e-24)

        rms = rms[np.isfinite(rms) & (rms > 0)]
        if rms.size < 8:
            continue

        for qi, q in enumerate(qs):
            if abs(q) < 1e-12:
                Fq[si, qi] = float(np.exp(np.mean(np.log(rms))))
            else:
                Fq[si, qi] = float((np.mean(rms ** q)) ** (1.0 / q))

    logS = np.log(sizes.astype(np.float64))
    Hq = np.full(qs.size, np.nan, dtype=np.float64)
    for qi in range(qs.size):
        yv = Fq[:, qi]
        ok = np.isfinite(yv) & (yv > 0)
        if np.sum(ok) < 5:
            continue
        Hq[qi] = np.polyfit(logS[ok], np.log(yv[ok]), 1)[0]

    if np.sum(np.isfinite(Hq)) < 5:
        return float("nan")

    tau = qs * Hq - 1.0
    alpha = np.gradient(tau, qs)
    alpha_ok = alpha[np.isfinite(alpha)]
    if alpha_ok.size < 3:
        return float("nan")
    return float(np.nanmax(alpha_ok) - np.nanmin(alpha_ok))


def mfdfa_delta_alpha_proxy(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 256:
        return float("nan")
    x = x - x.mean()
    y = np.cumsum(x)

    sizes = np.unique(np.floor(np.logspace(np.log10(8), np.log10(max(16, n // 4)), 8)).astype(int))
    qs = [-2.0, -1.0, 1.0, 2.0]
    hq = []

    for q in qs:
        Fs = []
        Ss = []
        for s in sizes:
            k = n // s
            if k < 4:
                continue
            y0 = y[: k * s].reshape(k, s)
            t = np.arange(s, dtype=np.float64)
            t_mean = t.mean()
            denom = np.sum((t - t_mean) ** 2)
            if denom <= 0:
                continue
            y_mean = y0.mean(axis=1, keepdims=True)
            cov = np.sum((t - t_mean) * (y0 - y_mean), axis=1) / denom
            intercept = y_mean.squeeze() - cov * t_mean
            trend = intercept[:, None] + cov[:, None] * t[None, :]
            detr = y0 - trend
            Fseg = np.sqrt(np.mean(detr ** 2, axis=1)) + 1e-12

            F = float(np.exp(np.mean(np.log(Fseg)))) if abs(q) < 1e-9 else float((np.mean(Fseg ** q)) ** (1.0 / q))
            if np.isfinite(F) and F > 0:
                Fs.append(F)
                Ss.append(float(s))

        if len(Fs) < 4:
            return float("nan")
        slope, _ = np.polyfit(np.log(np.array(Ss)), np.log(np.array(Fs)), 1)
        hq.append(float(slope))

    return float(max(hq) - min(hq))


# =========================
# Prediction Market Simulator
# =========================

@dataclass
class MarketQuote:
    prob_yes: float
    liquidity_depth: float
    horizon_steps: int
    oracle_delay_steps: int


def rolling_vol(logret: np.ndarray, window: int) -> float:
    if logret.size < max(8, window):
        return float("nan")
    return float(np.std(logret[-window:]))


def implied_prob_price_up(spot: float, strike: float, vol_step: float, horizon_steps: int) -> float:
    if horizon_steps <= 1 or vol_step <= 1e-12:
        return 0.5
    sig = vol_step * math.sqrt(horizon_steps)
    z = (math.log(strike / spot)) / (sig + 1e-12)
    p = 1.0 - stats.norm.cdf(z)
    return float(clamp(p, 1e-4, 1.0 - 1e-4))


def make_market_quote(model_prob: float, rng: np.random.Generator, params: SimParams) -> MarketQuote:
    noise = rng.normal(0.0, 0.015)
    prob = clamp(model_prob + noise, 0.01, 0.99)

    if rng.random() < params.undervaluation_spike_prob:
        prob = clamp(prob - params.undervaluation_spike_mag, 0.01, 0.99)

    depth = float(np.exp(rng.normal(np.log(2500.0), 0.6)))
    if rng.random() < 0.06:
        depth *= 0.15

    horizon_min = int(rng.integers(params.horizon_minutes_min, params.horizon_minutes_max + 1))
    horizon_steps = int((horizon_min * 60_000) // params.ms_per_step)

    delay_s = max(0.0, float(rng.normal(params.oracle_delay_seconds_mean, params.oracle_delay_seconds_std)))
    delay_steps = int((delay_s * 1000) // params.ms_per_step)

    return MarketQuote(prob_yes=prob, liquidity_depth=depth, horizon_steps=horizon_steps, oracle_delay_steps=delay_steps)


# =========================
# Symbolic Regression (tiny + fast)
# =========================

def tiny_symbolic_regression_forecast(x: np.ndarray, y: np.ndarray, degree: int = 3) -> float:
    if len(x) < degree + 2 or len(y) < degree + 2:
        return float("nan")
    k = degree + 2
    xs = x[-k:]
    ys = y[-k:]
    t = Symbol("t")
    try:
        poly = interpolate(list(zip(xs, ys)), t)
        f = lambdify(t, poly, "numpy")
        return float(f(xs[-1] + 1.0))
    except Exception:
        return float("nan")


# =========================
# Backtest Engine
# =========================

@dataclass
class Position:
    asset: str
    venue: str
    entry_step: int
    expiry_step: int
    resolve_step: int
    entry_prob: float
    stake_usd: float
    strike: float
    direction: str
    hedge_notional_usd: float
    hedge_entry_price: float
    costs_usd: float
    id: int


@dataclass
class TradeResult:
    id: int
    asset: str
    venue: str
    entry_step: int
    exit_step: int
    stake_usd: float
    pnl_usd: float
    win: int
    edge: float
    entry_prob: float
    model_prob: float
    liquidity_depth: float
    horizon_steps: int
    oracle_delay_steps: int
    hurst: float
    shannon: float
    transfer_entropy: float
    lle: float
    mf_delta_alpha: float


# =========================
# Venue Selection + Semi-Auto Confirmation
# =========================

class Venue(str, Enum):
    PAPER = "PAPER"            # simulation-only placeholder
    SPOT = "SPOT"              # no hedge
    MARGIN_CROSS = "MARGIN_CROSS"
    FUTURES = "FUTURES"

@dataclass(frozen=True)
class Signal:
    asset: str
    side: str                 # "LONG" only in this prototype (YES exposure)
    strength: float           # 0..1
    expected_rr: float        # rough proxy
    volatility: float         # sig * sqrt(T)
    edge: float               # post-cost edge (prob points)
    horizon_steps: int

@dataclass(frozen=True)
class AccountState:
    equity: float
    margin_ratio: float       # > 1.5 healthy-ish
    drawdown_frac: float      # 0..1

@dataclass(frozen=True)
class MarketState:
    liquidity_depth: float
    funding_rate: float       # per horizon (proxy)
    oi_momentum: float        # 0..1 proxy
    vol_regime: str           # "LOW"|"MED"|"HIGH"

class VenueSelector:
    """Heuristic scoring engine.
    In live trading, these inputs should be sourced from venue APIs.
    Here, we use consistent proxies so backtests stay deterministic.
    """

    def __init__(self) -> None:
        self.w_conf = 1.00
        self.w_rr = 0.85
        self.w_cap_eff = 0.60
        self.w_liq_risk = 0.90
        self.w_funding = 0.70
        self.w_margin = 1.10
        self.w_vol_liq = 1.15

    def _cap_eff(self, venue: Venue) -> float:
        return {
            Venue.SPOT: 0.35,
            Venue.MARGIN_CROSS: 0.65,
            Venue.FUTURES: 0.90,
            Venue.PAPER: 0.10,
        }[venue]

    def _liq_risk(self, venue: Venue) -> float:
        return {
            Venue.SPOT: 0.00,
            Venue.MARGIN_CROSS: 0.35,
            Venue.FUTURES: 0.60,
            Venue.PAPER: 0.00,
        }[venue]

    def score(self, venue: Venue, sig: Signal, acc: AccountState, mkt: MarketState) -> float:
        cap_eff = self._cap_eff(venue)
        liq_risk = self._liq_risk(venue)

        vol_pen = liq_risk * sig.volatility

        funding_pen = 0.0
        if venue == Venue.FUTURES:
            funding_pen = max(0.0, mkt.funding_rate) * 10.0

        margin_pen = 0.0
        if venue in (Venue.MARGIN_CROSS, Venue.FUTURES) and acc.margin_ratio < 1.5:
            margin_pen = (1.5 - acc.margin_ratio) * 2.5

        liq_pen = 0.0
        if venue != Venue.SPOT:
            liq_pen = self.w_vol_liq * (1.0 / max(250.0, mkt.liquidity_depth)) * 1000.0 * sig.volatility

        base = (self.w_conf * sig.strength) + (self.w_rr * (sig.expected_rr - 1.0)) + (self.w_cap_eff * cap_eff)
        score = (
            base
            + (0.45 * mkt.oi_momentum)
            + (2.0 * sig.edge)
            - (self.w_liq_risk * vol_pen)
            - (self.w_funding * funding_pen)
            - (self.w_margin * margin_pen)
            - liq_pen
        )
        return float(score)

    def choose(self, sig: Signal, acc: AccountState, mkt: MarketState) -> Tuple[Venue, Dict[str, float]]:
        candidates = [Venue.SPOT, Venue.MARGIN_CROSS, Venue.FUTURES]
        scores = {v.value: self.score(v, sig, acc, mkt) for v in candidates}
        best = max(candidates, key=lambda v: scores[v.value])

        if acc.margin_ratio < 1.3 and best in (Venue.MARGIN_CROSS, Venue.FUTURES):
            best = Venue.SPOT

        return best, scores

class Backtester:
    def __init__(self, params: SimParams, thresholds: Thresholds, costs: Costs) -> None:
        self.params = params
        self.thresholds = thresholds
        self.costs = costs
        self.rng = np.random.default_rng(params.seed)

        self.exec_mode = exec_mode.lower().strip()
        self.auto_yes = bool(auto_yes)
        self.venue_selector = VenueSelector()

        self.db = sqlite3.connect(":memory:")
        self._init_db()

        self.positions: List[Position] = []
        self.trade_results: List[TradeResult] = []
        self.equity_curve: List[float] = []
        self.equity: float = 100_000.0
        self._trade_id = 1

        # speed-critical cache
        self._last_ds_idx = -1
        self._last_inds: Dict[str, Dict[str, float]] = {a: {} for a in self.params.assets}

    def _init_db(self) -> None:
        cur = self.db.cursor()
        cur.execute(
            """
            CREATE TABLE trades (
                id INTEGER PRIMARY KEY,
                asset TEXT,
                venue TEXT,
                entry_step INTEGER,
                exit_step INTEGER,
                stake_usd REAL,
                pnl_usd REAL,
                win INTEGER,
                edge REAL,
                entry_prob REAL,
                model_prob REAL,
                liquidity_depth REAL,
                horizon_steps INTEGER,
                oracle_delay_steps INTEGER,
                hurst REAL,
                shannon REAL,
                transfer_entropy REAL,
                lle REAL,
                mf_delta_alpha REAL
            )
            """
        )
        self.db.commit()

    def _log_trade(self, tr: TradeResult) -> None:
        self.trade_results.append(tr)
        cur = self.db.cursor()
        cur.execute(
            """
            INSERT INTO trades
            (id, asset, venue, entry_step, exit_step, stake_usd, pnl_usd, win, edge,
             entry_prob, model_prob, liquidity_depth, horizon_steps, oracle_delay_steps,
             hurst, shannon, transfer_entropy, lle, mf_delta_alpha)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tr.id, tr.asset, tr.venue, tr.entry_step, tr.exit_step, tr.stake_usd, tr.pnl_usd, tr.win,
                tr.edge, tr.entry_prob, tr.model_prob, tr.liquidity_depth, tr.horizon_steps,
                tr.oracle_delay_steps, tr.hurst, tr.shannon, tr.transfer_entropy, tr.lle, tr.mf_delta_alpha
            ),
        )
        self.db.commit()

    def _downsample_series(self, spot_df: pd.DataFrame) -> pd.DataFrame:
        ds = max(1, self.params.indicator_ds_ms // self.params.ms_per_step)
        cols = ["t_ms", *self.params.assets]
        return spot_df[cols].iloc[::ds].reset_index(drop=True)

    def _compute_indicators(self, ds_df: pd.DataFrame, ds_idx: int) -> Dict[str, Dict[str, float]]:
        w = self.params.dfa_window
        if ds_idx < w + 5:
            return {a: {} for a in self.params.assets}

        out: Dict[str, Dict[str, float]] = {a: {} for a in self.params.assets}

        for a in self.params.assets:
            px = ds_df[a].to_numpy(dtype=np.float64)
            win_px = px[ds_idx - w: ds_idx]
            lr = np.diff(np.log(win_px + 1e-12))

            h_dfa = dfa_hurst(lr)
            h_rs, ok_rs = hurst_rs_stable_from_returns(lr)
            h = float(np.nanmedian([h_dfa, h_rs])) if ok_rs and np.isfinite(h_dfa) else (h_rs if ok_rs else h_dfa)

            sh = shannon_entropy_discrete(lr, bins=self.params.bins_for_entropy)
            lle = largest_lyapunov_exponent_proxy(lr)

            if self.params.use_full_mfdfa:
                mf = mfdfa_delta_alpha(lr, qs=np.array(self.params.mf_qs, dtype=float), order=1)
                if not np.isfinite(mf):
                    mf = mfdfa_delta_alpha_proxy(lr)
            else:
                mf = mfdfa_delta_alpha_proxy(lr)

            out[a]["hurst"] = float(h)
            out[a]["shannon"] = float(sh)
            out[a]["lle"] = float(lle)
            out[a]["mf_delta_alpha"] = float(mf)

        btc_lr = np.diff(np.log(ds_df["BTC"].to_numpy(dtype=np.float64)[ds_idx - w: ds_idx] + 1e-12))
        for a in self.params.assets:
            if a == "BTC":
                out[a]["transfer_entropy"] = 0.0
                continue
            lr_a = np.diff(np.log(ds_df[a].to_numpy(dtype=np.float64)[ds_idx - w: ds_idx] + 1e-12))
            out[a]["transfer_entropy"] = float(transfer_entropy_discrete(btc_lr, lr_a, bins=self.params.bins_for_entropy, lag=1))

        return out

    def _passes_arsenal(self, ind: Dict[str, float]) -> bool:
        checks = [
            ind.get("hurst", float("nan")) > self.thresholds.hurst_min,
            ind.get("shannon", float("nan")) < self.thresholds.shannon_entropy_max,
            ind.get("transfer_entropy", float("nan")) < self.thresholds.transfer_entropy_max,
            ind.get("lle", float("nan")) < self.thresholds.lle_max,
            ind.get("mf_delta_alpha", float("nan")) < self.thresholds.mf_delta_alpha_max,
        ]
        return all(bool(c) for c in checks)


def _confirm_trade(self, summary: str) -> bool:
    """Semi-automated confirmation.
    - exec_mode == 'auto': always accept
    - exec_mode == 'semi': prompt user (unless --auto-yes)
    """
    if self.exec_mode == "auto":
        return True
    if self.auto_yes:
        return True
    try:
        print("\n=== SIGNAL (SEMI-AUTO) ===")
        print(summary)
        ans = input("Confirm? [y/N]: ").strip().lower()
        return ans in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False

def _estimate_costs_for_venue(self, stake_usd: float, venue: Venue) -> float:
    """Venue-aware costs proxy (fees + gas + slippage)."""
    taker = bps_to_frac(self.costs.taker_fee_bps)
    perp = bps_to_frac(self.costs.perp_fee_bps)

    if venue == Venue.SPOT:
        fee = stake_usd * taker
        slip_mu = max(0.5, self.costs.slippage_bps_mean * 0.65)
    elif venue == Venue.MARGIN_CROSS:
        fee = stake_usd * (taker + 0.50 * perp)  # borrow/fees proxy
        slip_mu = self.costs.slippage_bps_mean * 1.05
    else:  # FUTURES
        fee = stake_usd * (taker + perp)
        slip_mu = self.costs.slippage_bps_mean * 1.15

    gas = max(0.0, self.rng.normal(self.costs.gas_usd_mean, self.costs.gas_usd_std))
    slip_bps = max(0.0, self.rng.normal(slip_mu, self.costs.slippage_bps_std))
    slip = stake_usd * bps_to_frac(slip_bps)
    return float(fee + gas + slip)

    def _estimate_costs(self, stake_usd: float) -> float:
        fee = stake_usd * (bps_to_frac(self.costs.taker_fee_bps) + bps_to_frac(self.costs.perp_fee_bps))
        gas = max(0.0, float(self.rng.normal(self.costs.gas_usd_mean, self.costs.gas_usd_std)))
        slip_bps = max(0.0, float(self.rng.normal(self.costs.slippage_bps_mean, self.costs.slippage_bps_std)))
        slip = stake_usd * bps_to_frac(slip_bps)
        return float(fee + gas + slip)

    def _hedge_size(self, stake_usd: float, vol_step: float, horizon_steps: int) -> float:
        sigT = vol_step * math.sqrt(max(1, horizon_steps))
        k = clamp(0.6 / (sigT + 1e-6), 0.5, 4.0)
        return float(stake_usd * k)

    def _resolve_binary_event(self, spot_T: float, strike: float) -> int:
        return 1 if spot_T > strike else 0

    def _inds(self, ds_df: pd.DataFrame, ds_idx: int) -> Dict[str, Dict[str, float]]:
        if ds_idx != self._last_ds_idx:
            self._last_inds = self._compute_indicators(ds_df, ds_idx)
            self._last_ds_idx = ds_idx
        return self._last_inds

    def run(self, spot_df: pd.DataFrame) -> None:
        ds_df = self._downsample_series(spot_df)

        market_update_ms = 5000
        market_update_steps = max(1, market_update_ms // self.params.ms_per_step)

        last_quote: Dict[str, Optional[MarketQuote]] = {a: None for a in self.params.assets}
        last_strike: Dict[str, float] = {a: float("nan") for a in self.params.assets}

        spot_np = {a: spot_df[a].to_numpy(dtype=np.float64) for a in self.params.assets}
        logret_np = {a: np.diff(np.log(spot_np[a] + 1e-12), prepend=np.log(spot_np[a][0] + 1e-12)) for a in self.params.assets}

        total_steps = int(spot_df.shape[0])
        ds_stride = max(1, self.params.indicator_ds_ms // self.params.ms_per_step)

        for step in range(total_steps):
            self.equity_curve.append(self.equity)

            if step % market_update_steps == 0:
                for a in self.params.assets:
                    s0 = float(spot_np[a][step])
                    strike = s0 * float(np.exp(self.rng.normal(0.0, 0.0025)))
                    last_strike[a] = strike

                    win = 30_000 // self.params.ms_per_step
                    vol = rolling_vol(logret_np[a][max(0, step - win): step + 1], window=max(32, win // 2))
                    vol = float(vol if np.isfinite(vol) else (np.std(logret_np[a][: step + 1]) + 1e-12))

                    tmp_horizon = int((10 * 60_000) // self.params.ms_per_step)
                    base_model = implied_prob_price_up(s0, strike, max(vol, 1e-12), tmp_horizon)
                    q = make_market_quote(base_model, self.rng, self.params)

                    model_prob = implied_prob_price_up(s0, strike, max(vol, 1e-12), q.horizon_steps)
                    q = MarketQuote(
                        prob_yes=clamp(q.prob_yes + 0.35 * (base_model - model_prob), 0.01, 0.99),
                        liquidity_depth=q.liquidity_depth,
                        horizon_steps=q.horizon_steps,
                        oracle_delay_steps=q.oracle_delay_steps,
                    )
                    last_quote[a] = q

            still_open: List[Position] = []
            for pos in self.positions:
                if step < pos.resolve_step:
                    still_open.append(pos)
                    continue

                spot_T = float(spot_np[pos.asset][min(pos.expiry_step, total_steps - 1)])
                outcome = self._resolve_binary_event(spot_T, pos.strike)

                pred_pnl = (1.0 - pos.entry_prob) * pos.stake_usd if outcome == 1 else -pos.entry_prob * pos.stake_usd
                hedge_exit_price = float(spot_np[pos.asset][min(pos.expiry_step, total_steps - 1)])
                hedge_pnl = (pos.hedge_entry_price - hedge_exit_price) / (pos.hedge_entry_price + 1e-12) * pos.hedge_notional_usd
                funding = float(self.rng.normal(0.0, 0.00008) * pos.hedge_notional_usd)

                pnl = pred_pnl + hedge_pnl + funding - pos.costs_usd
                self.equity += pnl

                entry_tr = next((tr for tr in self.trade_results if tr.id == pos.id), None)
                if entry_tr is None:
                    continue

                tr2 = TradeResult(
                    id=pos.id,
                    asset=pos.asset,
                    venue=getattr(pos, 'venue', 'FUTURES'),
                                        entry_step=pos.entry_step,
                    exit_step=step,
                    stake_usd=pos.stake_usd,
                    pnl_usd=float(pnl),
                    win=1 if pnl > 0 else 0,
                    edge=entry_tr.edge,
                    entry_prob=entry_tr.entry_prob,
                    model_prob=entry_tr.model_prob,
                    liquidity_depth=entry_tr.liquidity_depth,
                    horizon_steps=entry_tr.horizon_steps,
                    oracle_delay_steps=entry_tr.oracle_delay_steps,
                    hurst=entry_tr.hurst,
                    shannon=entry_tr.shannon,
                    transfer_entropy=entry_tr.transfer_entropy,
                    lle=entry_tr.lle,
                    mf_delta_alpha=entry_tr.mf_delta_alpha,
                )
                cur = self.db.cursor()
                cur.execute("DELETE FROM trades WHERE id = ?", (pos.id,))
                self.db.commit()
                self._log_trade(tr2)

            self.positions = still_open

            if len(self.positions) >= self.params.max_positions:
                continue

            ds_idx = step // ds_stride
            inds = self._inds(ds_df, ds_idx)

            for a in list(self.params.assets):
                q = last_quote[a]
                if q is None:
                    continue
                if q.liquidity_depth < self.params.liquidity_depth_threshold:
                    continue

                ind = inds.get(a, {})
                if not ind or not self._passes_arsenal(ind):
                    continue

                s0 = float(spot_np[a][step])
                strike = float(last_strike[a])

                win = 30_000 // self.params.ms_per_step
                vol = rolling_vol(logret_np[a][max(0, step - win): step + 1], window=max(32, win // 2))
                vol = float(vol if np.isfinite(vol) else (np.std(logret_np[a][: step + 1]) + 1e-12))

                model_prob = implied_prob_price_up(s0, strike, max(vol, 1e-12), q.horizon_steps)

                lr_short = logret_np[a][max(0, step - 40): step + 1]
                if lr_short.size >= 8:
                    x_feat = np.arange(lr_short.size, dtype=float)
                    y_feat = lr_short.astype(float)
                    lr_next = tiny_symbolic_regression_forecast(x_feat, y_feat, degree=3)
                    if np.isfinite(lr_next):
                        model_prob = clamp(model_prob + 0.12 * np.tanh(lr_next / (np.std(lr_short) + 1e-12)), 0.01, 0.99)

                market_prob = float(q.prob_yes)


                stake = self.equity * self.params.risk_per_trade

                # First-pass edge assumes FUTURES-level costs, then venue scoring re-checks edge.
                est_costs = self._estimate_costs_for_venue(stake, Venue.FUTURES)
                cost_prob = est_costs / (stake + 1e-12)

                edge = (model_prob - market_prob) - cost_prob
                if edge < self.thresholds.edge_post_costs:
                    continue

                # --- Venue selection (spot vs margin vs futures) ---
                strength = clamp((edge - self.thresholds.edge_post_costs) / 0.20, 0.0, 1.0)
                sigT = float(max(vol, 1e-12) * math.sqrt(max(1, q.horizon_steps)))
                expected_rr = float(clamp(1.0 + (edge / max(1e-6, self.thresholds.edge_post_costs)) * 0.6, 1.0, 6.0))

                margin_ratio = float(clamp(2.2 - 4.0 * sigT, 0.9, 3.0))
                if len(self.equity_curve) > 32:
                    eq = np.array(self.equity_curve, dtype=float)
                    peak = float(np.max(eq))
                    dd = float((self.equity - peak) / (peak + 1e-12))
                    drawdown = float(-min(0.0, dd))
                else:
                    drawdown = 0.0

                vol_regime = "LOW" if sigT < 0.01 else ("MED" if sigT < 0.03 else "HIGH")
                funding_rate = float(self.rng.normal(0.0, 0.00020))
                oi_momentum = float(clamp(abs(np.mean(lr_short)) / (np.std(lr_short) + 1e-12), 0.0, 1.0)) if lr_short.size >= 8 else 0.2

                sig = Signal(
                    asset=a,
                    side="LONG",
                    strength=float(strength),
                    expected_rr=float(expected_rr),
                    volatility=float(sigT),
                    edge=float(edge),
                    horizon_steps=int(q.horizon_steps),
                )
                acc = AccountState(equity=float(self.equity), margin_ratio=margin_ratio, drawdown_frac=drawdown)
                mkt = MarketState(liquidity_depth=float(q.liquidity_depth), funding_rate=funding_rate, oi_momentum=oi_momentum, vol_regime=vol_regime)

                venue, venue_scores = self.venue_selector.choose(sig, acc, mkt)

                # Recompute edge with venue-specific costs (so venue can flip on cost)
                est_costs = self._estimate_costs_for_venue(stake, venue)
                cost_prob = est_costs / (stake + 1e-12)
                edge = (model_prob - market_prob) - cost_prob
                if edge < self.thresholds.edge_post_costs:
                    continue

                summary = (
                    f"asset={a} venue={venue.value} step={step}\n"
                    f"edge={edge:.4f} model={model_prob:.3f} market={market_prob:.3f} cost_prob={cost_prob:.4f}\n"
                    f"H={ind['hurst']:.3f} sh={ind['shannon']:.3f} TE={ind['transfer_entropy']:.3f} LLE={ind['lle']:.5f} dA={ind['mf_delta_alpha']:.3f}\n"
                    f"liq={q.liquidity_depth:.0f} sigT={sigT:.4f} funding={funding_rate:.5f} margin_ratio={margin_ratio:.2f}\n"
                    f"scores={{{', '.join([f'{k}:{v:.2f}' for k,v in venue_scores.items()])}}}"
                )
                if not self._confirm_trade(summary):
                    continue

                expiry_step = min(total_steps - 1, step + q.horizon_steps)
                resolve_step = min(total_steps - 1, expiry_step + q.oracle_delay_steps)

                hedge_notional = self._hedge_size(stake, max(vol, 1e-12), q.horizon_steps)

                pos = Position(
                    asset=a,
                    venue=venue.value,
                    entry_step=step,
                    expiry_step=expiry_step,
                    resolve_step=resolve_step,
                    entry_prob=market_prob,
                    stake_usd=float(stake),
                    strike=strike,
                    direction="YES",
                    hedge_notional_usd=float(hedge_notional),
                    hedge_entry_price=float(s0),
                    costs_usd=float(est_costs),
                    id=self._trade_id,
                )

                tr_entry = TradeResult(
                    id=self._trade_id,
                    asset=a,
                    venue=venue.value,
                    entry_step=step,
                    exit_step=-1,
                    stake_usd=float(stake),
                    pnl_usd=0.0,
                    win=0,
                    edge=float(edge),
                    entry_prob=float(market_prob),
                    model_prob=float(model_prob),
                    liquidity_depth=float(q.liquidity_depth),
                    horizon_steps=int(q.horizon_steps),
                    oracle_delay_steps=int(q.oracle_delay_steps),
                    hurst=float(ind["hurst"]),
                    shannon=float(ind["shannon"]),
                    transfer_entropy=float(ind["transfer_entropy"]),
                    lle=float(ind["lle"]),
                    mf_delta_alpha=float(ind["mf_delta_alpha"]),
                )
                self._log_trade(tr_entry)

                self.positions.append(pos)
                self._trade_id += 1

                break

        # force-close leftover positions at end
        last_step = total_steps - 1
        for pos in list(self.positions):
            spot_T = float(spot_np[pos.asset][min(pos.expiry_step, last_step)])
            outcome = self._resolve_binary_event(spot_T, pos.strike)
            pred_pnl = (1.0 - pos.entry_prob) * pos.stake_usd if outcome == 1 else -pos.entry_prob * pos.stake_usd
            hedge_exit_price = float(spot_np[pos.asset][min(pos.expiry_step, last_step)])
            hedge_pnl = (pos.hedge_entry_price - hedge_exit_price) / (pos.hedge_entry_price + 1e-12) * pos.hedge_notional_usd
            funding = float(self.rng.normal(0.0, 0.00008) * pos.hedge_notional_usd)
            pnl = pred_pnl + hedge_pnl + funding - pos.costs_usd
            self.equity += pnl

        self.positions = []

    def stats(self) -> Dict[str, float]:
        if not self.trade_results:
            return {"trades": 0.0, "equity_end": float(self.equity)}

        df = pd.DataFrame([t.__dict__ for t in self.trade_results])
        df = df[df["exit_step"] >= 0].copy()
        if df.empty:
            return {"trades": 0.0, "equity_end": float(self.equity)}

        pnl = df["pnl_usd"].to_numpy(dtype=float)
        wins = df["win"].to_numpy(dtype=int)

        trades = float(len(df))
        win_rate = float(np.mean(wins)) if trades > 0 else float("nan")

        gross_profit = float(np.sum(pnl[pnl > 0]))
        gross_loss = float(-np.sum(pnl[pnl < 0]))
        profit_factor = float(gross_profit / (gross_loss + 1e-12))

        expectancy = float(np.mean(pnl))
        pnl_std = float(np.std(pnl) + 1e-12)
        sharpe_trade = float(expectancy / pnl_std)

        downside = pnl[pnl < 0]
        downside_std = float(np.std(downside) + 1e-12) if downside.size else 1e-12
        sortino_trade = float(expectancy / downside_std)

        eq = np.array(self.equity_curve, dtype=float)
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) / (peak + 1e-12)
        max_dd = float(np.min(dd))

        total_return = float(eq[-1] / (eq[0] + 1e-12) - 1.0)
        calmar = float(total_return / (abs(max_dd) + 1e-12))

        return {
            "trades": trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "expectancy_usd": expectancy,
            "sharpe_trade": sharpe_trade,
            "sortino_trade": sortino_trade,
            "max_drawdown": max_dd,
            "equity_end": float(eq[-1]),
            "total_return": total_return,
            "calmar": calmar,
        }


def export_trades_csv(bt: Backtester, path: str) -> None:
    df = pd.DataFrame([t.__dict__ for t in bt.trade_results])
    df = df[df["exit_step"] >= 0].copy()
    df.sort_values("id", inplace=True)
    df.to_csv(path, index=False)


def plot_equity_curve(eq: List[float]) -> None:
    arr = np.asarray(eq, dtype=float)
    plt.figure()
    plt.plot(arr)
    plt.title("Equity Curve (Sim)")
    plt.xlabel("Step")
    plt.ylabel("Equity (USD)")
    plt.tight_layout()
    plt.show()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline Prediction Market Backtest Simulator (Synthetic)")
    p.add_argument("--minutes", type=int, default=240, help="Total minutes simulated")
    p.add_argument("--seed", type=int, default=7, help="RNG seed")
    p.add_argument("--exec-mode", type=str, default="semi", choices=["auto", "semi"],
                   help="Execution mode: auto executes all signals; semi asks for confirmation.")
    p.add_argument("--auto-yes", action="store_true",
                   help="In semi mode, auto-confirm all signals (no prompt).")
    p.add_argument("--full-mfdfa", action="store_true", help="Use full MF-DFA (slower)")
    p.add_argument("--no-plot", action="store_true", help="Disable equity plot")
    p.add_argument("--no-csv", action="store_true", help="Disable trades CSV")
    p.add_argument("--csv", type=str, default="trades.csv", help="Trades CSV output path")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    params = SimParams(seed=args.seed, total_minutes=args.minutes).with_defaults()
    if args.full_mfdfa:
        object.__setattr__(params, "use_full_mfdfa", True)  # type: ignore[misc]
    if args.no_plot:
        object.__setattr__(params, "equity_plot", False)  # type: ignore[misc]
    if args.no_csv:
        object.__setattr__(params, "save_trades_csv", False)  # type: ignore[misc]
    object.__setattr__(params, "trades_csv_path", args.csv)  # type: ignore[misc]

    thresholds = Thresholds()
    costs = Costs()

    rng = np.random.default_rng(params.seed)
    spot_df = synth_spot_prices(params, rng)

    bt = Backtester(params, thresholds, costs, exec_mode=args.exec_mode, auto_yes=args.auto_yes)
    bt.run(spot_df)
    st = bt.stats()

    print("=== RESULTS ===")
    for k, v in st.items():
        print(f"{k:>16}: {v}")

    if params.save_trades_csv:
        export_trades_csv(bt, params.trades_csv_path)
        print(f"Saved trades: {params.trades_csv_path}")

    if params.equity_plot:
        plot_equity_curve(bt.equity_curve)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
