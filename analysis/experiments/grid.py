"""
grid.py - Enumerate all combinations and aggregate outcomes.

Two-stage approach for speed:
1. Precompute every (sweep, entry, sl, rr) outcome ONCE.
2. Apply filters (direction / trend / session) as pure row selections
   on the precomputed results.

This makes the 5000+ filter combinations cheap to evaluate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from analysis.liquidity import Sweep
from analysis.orderblocks import OrderBlock
from analysis.experiments.sim import (
    preprocess,
    sim_fvg_reversal,
    sim_fvg_failure,
    sim_sweep_break,
)


ENTRY_TYPES: Dict[str, Callable] = {
    "fvg_reversal": sim_fvg_reversal,
    "fvg_failure": sim_fvg_failure,
    "sweep_break": sim_sweep_break,
}

SL_TYPES = [
    "sweep_wick",
    "fvg_far",
    "atr_1", "atr_2", "atr_3",
    "fixed_5", "fixed_10", "fixed_20",
]

RR_TARGETS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

DIRECTION_FILTERS = ["all", "longs", "shorts"]
TREND_FILTERS = ["all", "with", "against"]
SESSION_FILTERS = ["all", "asia", "london", "ny", "london_ny"]


def _session_of(ts: pd.Timestamp) -> str:
    h = ts.hour
    if 0 <= h < 8:
        return "asia"
    if 8 <= h < 13:
        return "london"
    if 13 <= h < 21:
        return "ny"
    return "late"


def _trend_at(htf_trend: str, side: str) -> str:
    """Return 'with' or 'against' or 'unknown'."""
    htf_trend = htf_trend.upper()
    if "BULLISH" in htf_trend:
        htf_side = "long"
    elif "BEARISH" in htf_trend:
        htf_side = "short"
    else:
        return "unknown"
    return "with" if side == htf_side else "against"


def precompute_results(
    df: pd.DataFrame,
    sweeps: List[Sweep],
    fvgs: list,
    obs: List[OrderBlock],
    htf_trend: str,
) -> List[dict]:
    """Return one dict per (sweep, entry, sl, rr) combo that produced a trade."""
    pre = preprocess(df)
    sl_params = {"buffer": 0.05}
    results = []

    for sweep in sweeps:
        session = _session_of(sweep.ts)

        for entry_name, entry_fn in ENTRY_TYPES.items():
            for sl_type in SL_TYPES:
                for rr in RR_TARGETS:
                    trade = entry_fn(pre, sweep, fvgs, sl_type, rr, sl_params)
                    if trade is None:
                        continue

                    results.append({
                        "sweep_idx": sweep.sweep_idx,
                        "sweep_side": sweep.side,
                        "session": session,
                        "trade_side": trade["side"],
                        "trend_align": _trend_at(htf_trend, trade["side"]),
                        "entry_type": entry_name,
                        "sl_type": sl_type,
                        "rr_target": rr,
                        "result": trade["result"],
                        "r": trade["r"],
                        "bars": trade["bars"],
                    })

    return results


@dataclass
class ComboStats:
    entry_type: str
    sl_type: str
    rr_target: float
    direction: str
    trend: str
    session: str
    trades: int
    wins: int
    losses: int
    opens: int
    win_rate: float
    total_r: float
    expectancy: float
    profit_factor: float


def _stats(sub: pd.DataFrame) -> dict:
    """Aggregate stats for one filtered subset."""
    wins = int((sub["result"] == "win").sum())
    losses = int((sub["result"] == "loss").sum())
    opens = int((sub["result"] == "open").sum())
    closed = wins + losses
    win_rate = wins / closed if closed > 0 else 0.0
    total_r = float(sub["r"].sum())

    # Profit factor = gross wins / gross losses
    gross_win = float(sub.loc[sub["result"] == "win", "r"].sum())
    gross_loss = -float(sub.loc[sub["result"] == "loss", "r"].sum())
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    return {
        "trades": len(sub),
        "wins": wins,
        "losses": losses,
        "opens": opens,
        "win_rate": win_rate,
        "total_r": total_r,
        "expectancy": total_r / max(1, len(sub)),
        "profit_factor": pf,
    }


def run_grid(results: List[dict], min_trades: int = 10) -> pd.DataFrame:
    """Iterate every filter combination and compute stats."""
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    rows = []
    # We deliberately don't cross entry_type/sl_type/rr with filters in a full
    # cartesian product this round — that would be 168 * 45 = 7,560 rows just
    # for one sweeps set. Instead: first rank the CORE, then apply filters on
    # the winner. Two-phase search.

    # Phase 1: rank by entry_type / sl_type / rr_target, no filters
    for entry_type in ENTRY_TYPES:
        for sl_type in SL_TYPES:
            for rr in RR_TARGETS:
                sub = df[(df["entry_type"] == entry_type)
                         & (df["sl_type"] == sl_type)
                         & (df["rr_target"] == rr)]
                if len(sub) < min_trades:
                    continue
                stats = _stats(sub)
                rows.append({
                    "entry_type": entry_type,
                    "sl_type": sl_type,
                    "rr_target": rr,
                    "direction": "all",
                    "trend": "all",
                    "session": "all",
                    **stats,
                })

    # Phase 2: for the top-5 cores, apply all filter combinations
    phase1 = pd.DataFrame(rows).sort_values("expectancy", ascending=False)
    top_cores = phase1.head(5)

    for _, core in top_cores.iterrows():
        sub_core = df[(df["entry_type"] == core["entry_type"])
                      & (df["sl_type"] == core["sl_type"])
                      & (df["rr_target"] == core["rr_target"])]

        for direction in DIRECTION_FILTERS:
            for trend in TREND_FILTERS:
                for session in SESSION_FILTERS:
                    sub = sub_core.copy()
                    if direction == "longs":
                        sub = sub[sub["trade_side"] == "long"]
                    elif direction == "shorts":
                        sub = sub[sub["trade_side"] == "short"]
                    if trend == "with":
                        sub = sub[sub["trend_align"] == "with"]
                    elif trend == "against":
                        sub = sub[sub["trend_align"] == "against"]
                    if session == "london_ny":
                        sub = sub[sub["session"].isin(["london", "ny"])]
                    elif session != "all":
                        sub = sub[sub["session"] == session]

                    if len(sub) < min_trades:
                        continue
                    stats = _stats(sub)
                    rows.append({
                        "entry_type": core["entry_type"],
                        "sl_type": core["sl_type"],
                        "rr_target": core["rr_target"],
                        "direction": direction,
                        "trend": trend,
                        "session": session,
                        **stats,
                    })

    return pd.DataFrame(rows)