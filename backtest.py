"""
backtest.py — lightweight backtesting + Monte Carlo robustness

This is intentionally a *skeleton*:
- For real Polymarket backtests, you’d ingest:
    - Binance spot candles (or trades)
    - Gamma market metadata (endDate/strike/underlying)
    - CLOB historical prices for the YES token (prices-history endpoint)
- Here we provide a synthetic generator that includes heavy tails (alpha-stable),
  then compare Sharpe with econophysics filters ON vs OFF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from config import Settings
from utils import (
    sample_alpha_stable,
    log_returns,
    hurst_rs,
    shannon_entropy_returns,
    lyapunov_rosenstein,
    sharpe_ratio,
    bootstrap_sharpe,
    clamp,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _p_above(spot: float, strike: float, sigma: float, T: float) -> float:
    sigT = max(1e-9, sigma * math.sqrt(T))
    d = (math.log(max(spot, 1e-12) / max(strike, 1e-12)) - 0.5 * sigT * sigT) / sigT
    return float(clamp(_norm_cdf(d), 0.0, 1.0))


@dataclass(slots=True)
class SimTrade:
    entry_t: int
    expiry_t: int
    strike: float
    entry_price: float
    shares: float
    pnl: float


def run_synthetic_backtest(settings: Settings, *, minutes: int = 240) -> None:
    """
    Generates a heavy-tailed price path, spawns a stream of 10-min markets,
    and executes a simplified 'buy YES if edge+filters' policy.

    Output: Sharpe for filters OFF vs ON, plus bootstrap CI.
    """
    rng = np.random.default_rng(settings.BACKTEST_SEED)

    # --- simulate 1-second returns with alpha-stable tails ---
    n = minutes * 60
    alpha = 1.6
    rets = sample_alpha_stable(alpha=alpha, beta=0.0, size=n, scale=0.00025, loc=0.0)
    price = np.empty(n + 1, dtype=float)
    price[0] = 60_000.0
    for i in range(n):
        price[i + 1] = price[i] * math.exp(float(rets[i]))

    df = pd.DataFrame({"t": np.arange(n + 1, dtype=int), "price": price})
    df["ret"] = np.log(df["price"]).diff()

    # --- market stream ---
    def simulate(filters_on: bool) -> List[float]:
        balance = settings.PAPER_START_USDC
        trades: List[SimTrade] = []
        open_pos: Dict[int, SimTrade] = {}  # expiry_t -> trade
        rets_out: List[float] = []

        for t in range(60, n - 600):
            spot = float(price[t])
            # spawn a new market every 60s, expiring in 600s
            if t % 60 == 0:
                strike = spot * (1.0 + rng.normal(0.0, 0.0015))
                hist = price[max(0, t - 900):t]
                r = log_returns(hist)
                sigma = float(np.std(r) + 1e-12)
                p_true = _p_above(spot, strike, sigma, T=600.0)
                # price has noise/mispricing
                mis = float(rng.uniform(-0.06, 0.06))
                mkt_price = float(clamp(p_true - mis, 0.02, 0.98))

                # edge after costs
                fee_prob = settings.TAKER_FEE_BPS / 10_000.0
                gas_prob = settings.GAS_USDC_ESTIMATE / max(settings.MAX_USDC_PER_TRADE, 1e-9)
                edge = (p_true - mkt_price) - (fee_prob + gas_prob)

                # econophysics filters (same spirit as live)
                ok = edge >= settings.MIN_EDGE
                if ok and filters_on and settings.USE_ECONO and len(hist) >= 700:
                    H = hurst_rs(hist[-600:], max_lag=20)
                    E = shannon_entropy_returns(hist[-600:], bins=30)
                    L = lyapunov_rosenstein(r[-800:], emb_dim=6, tau=1, max_t=18)
                    ok = ok and (H >= settings.HURST_MIN) and (E <= settings.ENTROPY_MAX) and (L <= settings.LLE_MAX)

                if ok and balance > 5:
                    size = min(settings.MAX_USDC_PER_TRADE, balance * settings.RISK_PER_TRADE)
                    shares = size / mkt_price
                    balance -= size  # fees ignored for simplicity
                    trade = SimTrade(entry_t=t, expiry_t=t + 600, strike=strike, entry_price=mkt_price, shares=shares, pnl=0.0)
                    open_pos[trade.expiry_t] = trade

            # settle
            if t in open_pos:
                tr = open_pos.pop(t)
                yes = float(price[t]) > tr.strike
                payoff = tr.shares * (1.0 if yes else 0.0)
                pnl = payoff - (tr.shares * tr.entry_price)
                balance += (tr.shares * tr.entry_price + pnl)
                tr.pnl = pnl
                trades.append(tr)
                rets_out.append(pnl / max(tr.shares * tr.entry_price, 1e-9))

        return rets_out

    r_off = simulate(filters_on=False)
    r_on = simulate(filters_on=True)

    sh_off = sharpe_ratio(r_off)
    sh_on = sharpe_ratio(r_on)
    m_off, ci_off = bootstrap_sharpe(r_off, n=400, seed=settings.BACKTEST_SEED)
    m_on, ci_on = bootstrap_sharpe(r_on, n=400, seed=settings.BACKTEST_SEED + 1)

    print("=== Synthetic Backtest (heavy-tailed alpha-stable returns) ===")
    print(f"Trades (filters OFF): {len(r_off)} | Sharpe: {sh_off:.2f} | bootstrap mean {m_off:.2f} (p05={ci_off[0]:.2f}, p95={ci_off[1]:.2f})")
    print(f"Trades (filters  ON): {len(r_on)} | Sharpe: {sh_on:.2f} | bootstrap mean {m_on:.2f} (p05={ci_on[0]:.2f}, p95={ci_on[1]:.2f})")
    print("Interpretation: if filters ON yields higher Sharpe with similar trade count, "
          "econophysics gates are likely filtering chaotic/heavy-tail bursts. If trade count collapses, "
          "relax HURST_MIN / ENTROPY_MAX / LLE_MAX or reduce lookbacks.")


if __name__ == '__main__':
    s = Settings()
    # Example tuning for synthetic run (more trades):
    s.MIN_EDGE = 0.02
    s.HURST_MIN = 0.54
    s.ENTROPY_MAX = 2.2
    s.LLE_MAX = 0.04
    run_synthetic_backtest(s, minutes=240)
